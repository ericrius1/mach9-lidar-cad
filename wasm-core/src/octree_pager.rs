//! True O(1) Leaf-Only LRU VRAM Page Cache & Sibling-Group Atomic Octree Pager
//!
//! Supports BOTH:
//!   - Mode 0 (Replacement HLOD): atomic sibling-group paging & leaf-only O(1) LRU eviction
//!     so `parent.allChildrenResident` flips cleanly with zero holes & zero double-draw overlap.
//!   - Mode 1 (Additive COPC): independent Reserve -> Fill -> Publish state machine for async
//!     HTTP Range `.copc.laz` streaming (Phase 4).

use std::cell::RefCell;

const PT_RESIDENT_BIT: u32 = 0x4000_0000;
const PT_ALL_KIDS_BIT: u32 = 0x8000_0000;
const PT_SLOT_MASK: u32 = 0x00ff_ffff;
const ARENA_SLOTS: u32 = 16384;

pub const STATE_ABSENT: u8 = 0;
pub const STATE_RESERVED: u8 = 1;
pub const STATE_RESIDENT: u8 = 2;

struct OctreePager {
    node_count: usize,
    max_slots: usize,
    mode: u32, // 0 = Replacement HLOD, 1 = Additive COPC

    parents: Vec<i32>,
    child_first: Vec<u32>,
    child_count: Vec<u8>,
    levels: Vec<u8>,

    page_table: Vec<u32>,
    node_state: Vec<u8>,
    slot_to_node: Vec<i32>,
    node_to_slot: Vec<i32>,
    resident_child_count: Vec<u8>,
    pinned_slot: Vec<u8>,
    last_touched: Vec<u32>,

    // Intrusive O(1) leaf-only doubly-linked LRU list (head = coldest, tail = hottest)
    prev_slot: Vec<i32>,
    next_slot: Vec<i32>,
    lru_head: i32,
    lru_tail: i32,

    free_stack: Vec<u32>,
    seen_stamp: Vec<u32>,
    stamp_gen: u32,

    cached_pages: u32,
    paged_in_total: u32,
    evicted_total: u32,
}

impl OctreePager {
    fn new(
        node_count: usize,
        max_slots: usize,
        mode: u32,
        parents: &[i32],
        child_first: &[u32],
        child_count: &[u8],
        levels: &[u8],
    ) -> Self {
        let mut free_stack = Vec::with_capacity(max_slots);
        for i in (0..max_slots).rev() {
            free_stack.push(i as u32);
        }
        Self {
            node_count,
            max_slots,
            mode,
            parents: parents.to_vec(),
            child_first: child_first.to_vec(),
            child_count: child_count.to_vec(),
            levels: levels.to_vec(),
            page_table: vec![0u32; node_count],
            node_state: vec![STATE_ABSENT; node_count],
            slot_to_node: vec![-1i32; max_slots],
            node_to_slot: vec![-1i32; node_count],
            resident_child_count: vec![0u8; node_count],
            pinned_slot: vec![0u8; max_slots],
            last_touched: vec![0u32; max_slots],
            prev_slot: vec![-1i32; max_slots],
            next_slot: vec![-1i32; max_slots],
            lru_head: -1,
            lru_tail: -1,
            free_stack,
            seen_stamp: vec![0u32; node_count],
            stamp_gen: 1,
            cached_pages: 0,
            paged_in_total: 0,
            evicted_total: 0,
        }
    }

    #[inline]
    fn lru_in_list(&self, slot: usize) -> bool {
        self.lru_head == slot as i32 || self.prev_slot[slot] >= 0 || self.next_slot[slot] >= 0
    }

    #[inline]
    fn lru_remove(&mut self, slot: usize) {
        let p = self.prev_slot[slot];
        let n = self.next_slot[slot];
        if p >= 0 {
            self.next_slot[p as usize] = n;
        } else if self.lru_head == slot as i32 {
            self.lru_head = n;
        }
        if n >= 0 {
            self.prev_slot[n as usize] = p;
        } else if self.lru_tail == slot as i32 {
            self.lru_tail = p;
        }
        self.prev_slot[slot] = -1;
        self.next_slot[slot] = -1;
    }

    #[inline]
    fn lru_push_tail(&mut self, slot: usize) {
        self.prev_slot[slot] = self.lru_tail;
        self.next_slot[slot] = -1;
        if self.lru_tail >= 0 {
            self.next_slot[self.lru_tail as usize] = slot as i32;
        } else {
            self.lru_head = slot as i32;
        }
        self.lru_tail = slot as i32;
    }

    fn assign_node(
        &mut self,
        node: usize,
        slot: usize,
        pin: bool,
        frame_num: u32,
        dirty: &mut Vec<(u32, u32)>,
    ) -> [u32; 4] {
        self.slot_to_node[slot] = node as i32;
        self.node_to_slot[node] = slot as i32;
        self.node_state[node] = STATE_RESIDENT;
        self.pinned_slot[slot] = if pin { 1 } else { 0 };
        self.last_touched[slot] = frame_num;

        // Leaf-only LRU invariant: only unpinned slots with 0 resident children sit in the LRU list!
        if !pin && self.resident_child_count[node] == 0 {
            self.lru_push_tail(slot);
        }

        let kids = self.child_count[node];
        let all_kids = if kids > 0 && self.resident_child_count[node] == kids {
            PT_ALL_KIDS_BIT
        } else {
            0
        };
        let pt_val = ((slot as u32) & PT_SLOT_MASK) | PT_RESIDENT_BIT | all_kids;
        self.page_table[node] = pt_val;
        dirty.push((node as u32, pt_val));

        let parent = self.parents[node];
        if parent >= 0 {
            let p = parent as usize;
            if self.resident_child_count[p] == 0 {
                let p_slot = self.node_to_slot[p];
                if p_slot >= 0 && self.lru_in_list(p_slot as usize) {
                    self.lru_remove(p_slot as usize);
                }
            }
            self.resident_child_count[p] = self.resident_child_count[p].saturating_add(1);
            if self.mode == 0 && self.node_to_slot[p] >= 0 && self.resident_child_count[p] == self.child_count[p] {
                self.page_table[p] |= PT_ALL_KIDS_BIT;
                dirty.push((p as u32, self.page_table[p]));
            }
        }

        self.cached_pages += 1;
        self.paged_in_total += 1;

        let arena_idx = (slot as u32) / ARENA_SLOTS;
        let local_slot = (slot as u32) - arena_idx * ARENA_SLOTS;
        [node as u32, slot as u32, arena_idx, local_slot]
    }

    /// Pre-count evictable leaf slots (up to `needed`) so sibling-group allocation NEVER evicts and rolls back!
    fn count_evictable_leaves(&self, frame_num: u32, protect_node: usize, needed: usize) -> usize {
        let mut cur = self.lru_head;
        let mut steps = 0usize;
        let mut found = 0usize;
        while cur >= 0 && steps < 128 && found < needed {
            let s = cur as usize;
            let node_i = self.slot_to_node[s];
            if node_i >= 0 {
                let n = node_i as usize;
                if n != protect_node
                    && self.pinned_slot[s] == 0
                    && self.node_state[n] == STATE_RESIDENT
                    && self.resident_child_count[n] == 0
                    && frame_num.wrapping_sub(self.last_touched[s]) >= 8
                {
                    found += 1;
                }
            }
            cur = self.next_slot[s];
            steps += 1;
        }
        found
    }

    #[inline]
    fn evict_slot_unchecked(&mut self, s: usize, dirty: &mut Vec<(u32, u32)>) {
        let node_i = self.slot_to_node[s];
        if node_i < 0 {
            return;
        }
        let n = node_i as usize;
        if self.lru_in_list(s) {
            self.lru_remove(s);
        }
        self.slot_to_node[s] = -1;
        self.node_to_slot[n] = -1;
        self.node_state[n] = STATE_ABSENT;
        self.page_table[n] = 0;
        dirty.push((n as u32, 0));

        let parent = self.parents[n];
        if parent >= 0 {
            let p = parent as usize;
            if self.resident_child_count[p] > 0 {
                self.resident_child_count[p] -= 1;
            }
            if (self.page_table[p] & PT_ALL_KIDS_BIT) != 0 {
                self.page_table[p] &= !PT_ALL_KIDS_BIT;
                dirty.push((p as u32, self.page_table[p]));
            }
            if self.resident_child_count[p] == 0 {
                let p_slot = self.node_to_slot[p];
                if p_slot >= 0
                    && self.pinned_slot[p_slot as usize] == 0
                    && self.node_state[p] == STATE_RESIDENT
                    && !self.lru_in_list(p_slot as usize)
                {
                    self.lru_push_tail(p_slot as usize);
                }
            }
        }

        self.cached_pages = self.cached_pages.saturating_sub(1);
        self.evicted_total += 1;
    }

    /// True O(1) leaf-only LRU eviction; in Mode 0 evicts the victim's entire leaf sibling group atomically
    /// (returning surplus slots to `free_stack`) so zero orphan siblings remain under pressure!
    fn evict_one_leaf(&mut self, frame_num: u32, protect_node: usize, dirty: &mut Vec<(u32, u32)>) -> Option<usize> {
        let mut cur = self.lru_head;
        let mut steps = 0usize;
        while cur >= 0 && steps < 128 {
            let s = cur as usize;
            let next = self.next_slot[s];
            let node_i = self.slot_to_node[s];
            if node_i >= 0 {
                let n = node_i as usize;
                if n != protect_node
                    && self.pinned_slot[s] == 0
                    && self.node_state[n] == STATE_RESIDENT
                    && self.resident_child_count[n] == 0
                    && frame_num.wrapping_sub(self.last_touched[s]) >= 8
                {
                    let parent = self.parents[n];
                    self.evict_slot_unchecked(s, dirty);

                    // Atomic Mode 0 sibling-group cleanup: if all remaining siblings of `parent` are also unpinned leaves,
                    // evict the whole sibling group cleanly so parent returns to the active cut with zero orphan slots!
                    if self.mode == 0 && parent >= 0 {
                        let p = parent as usize;
                        let first = self.child_first[p] as usize;
                        let cnt = (self.child_count[p] as usize).min(8);
                        let mut all_evictable = true;
                        for k in 0..cnt {
                            let cid = first + k;
                            if cid >= self.node_count { continue; }
                            let cs = self.node_to_slot[cid];
                            if cs >= 0 {
                                if cid == protect_node
                                    || self.pinned_slot[cs as usize] != 0
                                    || self.node_state[cid] != STATE_RESIDENT
                                    || self.resident_child_count[cid] != 0
                                {
                                    all_evictable = false;
                                    break;
                                }
                            }
                        }
                        if all_evictable {
                            for k in 0..cnt {
                                let cid = first + k;
                                if cid >= self.node_count { continue; }
                                let cs = self.node_to_slot[cid];
                                if cs >= 0 {
                                    self.evict_slot_unchecked(cs as usize, dirty);
                                    self.free_stack.push(cs as u32);
                                }
                            }
                        }
                    }

                    return Some(s);
                }
            }
            cur = next;
            steps += 1;
        }
        None
    }

    /// Mode 1 (COPC async HTTP Range): reserve a non-evictable slot (`STATE_RESERVED`) without publishing to pageTable!
    fn reserve_node(&mut self, node: usize, frame_num: u32, dirty: &mut Vec<(u32, u32)>) -> Option<[u32; 4]> {
        if node >= self.node_count || self.node_state[node] != STATE_ABSENT {
            return None;
        }
        let slot = self
            .free_stack
            .pop()
            .map(|s| s as usize)
            .or_else(|| self.evict_one_leaf(frame_num, usize::MAX, dirty))?;
        self.slot_to_node[slot] = node as i32;
        self.node_to_slot[node] = slot as i32;
        self.node_state[node] = STATE_RESERVED;
        self.pinned_slot[slot] = 0;
        self.last_touched[slot] = frame_num;
        // Intentionally NOT inserted into LRU and NOT set in page_table until `publish_node`!
        let arena_idx = (slot as u32) / ARENA_SLOTS;
        let local_slot = (slot as u32) - arena_idx * ARENA_SLOTS;
        Some([node as u32, slot as u32, arena_idx, local_slot])
    }

    /// Mode 1 (COPC): publish a filled `STATE_RESERVED` slot to `STATE_RESIDENT` and return `[node, pageTableVal]`.
    fn publish_node(&mut self, node: usize, frame_num: u32) -> Option<(u32, u32)> {
        if node >= self.node_count || self.node_state[node] != STATE_RESERVED {
            return None;
        }
        let slot_i = self.node_to_slot[node];
        if slot_i < 0 {
            return None;
        }
        let slot = slot_i as usize;
        self.node_state[node] = STATE_RESIDENT;
        self.last_touched[slot] = frame_num;
        let pt_val = PT_RESIDENT_BIT | ((slot as u32) & PT_SLOT_MASK);
        self.page_table[node] = pt_val;
        self.lru_push_tail(slot);
        self.cached_pages += 1;
        self.paged_in_total += 1;
        Some((node as u32, pt_val))
    }

    /// Mode 1 (COPC): cancel an in-flight `STATE_RESERVED` slot (e.g. aborted fetch) and return slot to `free_stack`.
    fn cancel_node(&mut self, node: usize) -> bool {
        if node >= self.node_count || self.node_state[node] != STATE_RESERVED {
            return false;
        }
        let slot_i = self.node_to_slot[node];
        self.node_state[node] = STATE_ABSENT;
        self.node_to_slot[node] = -1;
        if slot_i >= 0 {
            let slot = slot_i as usize;
            self.slot_to_node[slot] = -1;
            self.free_stack.push(slot as u32);
        }
        true
    }

    fn touch_bitset(&mut self, words: &[u32], frame_num: u32) {
        let max_words = (self.max_slots + 31) / 32;
        let n_words = words.len().min(max_words);
        for (wi, &word) in words.iter().take(n_words).enumerate() {
            let mut w = word;
            while w != 0 {
                let bit = w.trailing_zeros() as usize;
                w &= w - 1;
                let slot = (wi << 5) | bit;
                if slot < self.max_slots && self.slot_to_node[slot] >= 0 {
                    self.last_touched[slot] = frame_num;
                    if self.pinned_slot[slot] == 0
                        && self.lru_in_list(slot)
                        && self.lru_tail != slot as i32
                    {
                        self.lru_remove(slot);
                        self.lru_push_tail(slot);
                    }
                }
            }
        }
    }

    fn process_requests(
        &mut self,
        req_pairs: &[u32],
        req_count: usize,
        max_pages: usize,
        frame_num: u32,
        jobs_out: &mut Vec<[u32; 4]>,
        dirty_out: &mut Vec<(u32, u32)>,
    ) {
        self.stamp_gen = self.stamp_gen.wrapping_add(1);
        if self.stamp_gen == 0 {
            self.seen_stamp.fill(0);
            self.stamp_gen = 1;
        }

        let cap = req_count.min(req_pairs.len() / 2);
        if self.mode == 0 {
            // Replacement HLOD: group by parent so sibling groups load atomically!
            let mut groups: Vec<(usize, u32)> = Vec::with_capacity(cap.min(512));
            for i in 0..cap {
                let node = req_pairs[i * 2] as usize;
                let prio = req_pairs[i * 2 + 1];
                if node >= self.node_count || self.node_to_slot[node] >= 0 {
                    continue;
                }
                let parent = self.parents[node];
                if parent < 0 || self.node_to_slot[parent as usize] < 0 {
                    continue;
                }
                let p = parent as usize;
                if self.seen_stamp[p] == self.stamp_gen {
                    continue;
                }
                self.seen_stamp[p] = self.stamp_gen;
                groups.push((p, prio));
            }
            groups.sort_unstable_by(|a, b| b.1.cmp(&a.1));

            let mut missing = [0usize; 8];
            let mut reserved = [0usize; 8];
            for &(p, _) in &groups {
                if jobs_out.len() >= max_pages {
                    break;
                }
                let first = self.child_first[p] as usize;
                let cnt = (self.child_count[p] as usize).min(8);
                let mut m_len = 0usize;
                for k in 0..cnt {
                    let cid = first + k;
                    if cid < self.node_count && self.node_to_slot[cid] < 0 {
                        missing[m_len] = cid;
                        m_len += 1;
                    }
                }
                if m_len == 0 || jobs_out.len() + m_len > max_pages {
                    continue;
                }
                // Pre-verify enough free + evictable slots exist BEFORE evicting anything (zero partial rollback!)
                let free_avail = self.free_stack.len();
                if free_avail < m_len {
                    let need_evict = m_len - free_avail;
                    if self.count_evictable_leaves(frame_num, p, need_evict) < need_evict {
                        break;
                    }
                }
                let mut r_len = 0usize;
                for _ in 0..m_len {
                    let slot_opt = self
                        .free_stack
                        .pop()
                        .map(|s| s as usize)
                        .or_else(|| self.evict_one_leaf(frame_num, p, dirty_out));
                    if let Some(s) = slot_opt {
                        reserved[r_len] = s;
                        r_len += 1;
                    } else {
                        break;
                    }
                }
                if r_len < m_len {
                    for k in 0..r_len {
                        self.free_stack.push(reserved[k] as u32);
                    }
                    break;
                }
                for k in 0..m_len {
                    jobs_out.push(self.assign_node(
                        missing[k],
                        reserved[k],
                        false,
                        frame_num,
                        dirty_out,
                    ));
                }
            }
        } else {
            // Additive COPC mode: independent per-node Reserve -> Fill -> Publish
            let mut cands: Vec<(usize, u32)> = Vec::with_capacity(cap.min(512));
            for i in 0..cap {
                let node = req_pairs[i * 2] as usize;
                let prio = req_pairs[i * 2 + 1];
                if node >= self.node_count || self.node_state[node] != STATE_ABSENT {
                    continue;
                }
                if self.seen_stamp[node] == self.stamp_gen {
                    continue;
                }
                self.seen_stamp[node] = self.stamp_gen;
                cands.push((node, prio));
            }
            cands.sort_unstable_by(|a, b| b.1.cmp(&a.1));
            for &(node, _) in cands.iter().take(max_pages) {
                let slot_opt = self
                    .free_stack
                    .pop()
                    .map(|s| s as usize)
                    .or_else(|| self.evict_one_leaf(frame_num, usize::MAX, dirty_out));
                if let Some(s) = slot_opt {
                    jobs_out.push(self.assign_node(node, s, false, frame_num, dirty_out));
                } else {
                    break;
                }
            }
        }
    }
}

thread_local! {
    static PAGER: RefCell<Option<OctreePager>> = const { RefCell::new(None) };
}

#[no_mangle]
pub extern "C" fn pager_init(
    node_count: usize,
    max_slots: usize,
    mode: u32,
    parents_ptr: *const i32,
    child_first_ptr: *const u32,
    child_count_ptr: *const u8,
    levels_ptr: *const u8,
) -> i32 {
    if node_count == 0
        || max_slots == 0
        || parents_ptr.is_null()
        || child_first_ptr.is_null()
        || child_count_ptr.is_null()
        || levels_ptr.is_null()
    {
        return -1;
    }
    unsafe {
        let parents = std::slice::from_raw_parts(parents_ptr, node_count);
        let child_first = std::slice::from_raw_parts(child_first_ptr, node_count);
        let child_count = std::slice::from_raw_parts(child_count_ptr, node_count);
        let levels = std::slice::from_raw_parts(levels_ptr, node_count);
        PAGER.with(|cell| {
            *cell.borrow_mut() = Some(OctreePager::new(
                node_count,
                max_slots,
                mode,
                parents,
                child_first,
                child_count,
                levels,
            ));
        });
    }
    0
}

#[no_mangle]
pub extern "C" fn pager_pin_initial(
    max_init_level: u32,
    pin_l1: u32,
    out_jobs_ptr: *mut u32,
    max_jobs: usize,
    out_dirty_ptr: *mut u32,
    max_dirty: usize,
    out_counts_ptr: *mut u32, // [job_count, dirty_count]
) -> i32 {
    if out_jobs_ptr.is_null() || out_dirty_ptr.is_null() || out_counts_ptr.is_null() {
        return -1;
    }
    PAGER.with(|cell| {
        let mut borrow = cell.borrow_mut();
        let Some(pager) = borrow.as_mut() else {
            return -2;
        };
        let mut jobs: Vec<[u32; 4]> = Vec::with_capacity(4096);
        let mut dirty: Vec<(u32, u32)> = Vec::with_capacity(4096);
        for n in 0..pager.node_count {
            let lvl = pager.levels[n] as u32;
            if lvl > max_init_level || jobs.len() >= max_jobs {
                break;
            }
            let Some(slot) = pager.free_stack.pop() else {
                break;
            };
            let pin = lvl == 0 || pin_l1 != 0;
            jobs.push(pager.assign_node(n, slot as usize, pin, 1, &mut dirty));
        }
        unsafe {
            let j_n = jobs.len().min(max_jobs);
            let j_slice = std::slice::from_raw_parts_mut(out_jobs_ptr, j_n * 4);
            for (i, j) in jobs.iter().take(j_n).enumerate() {
                j_slice[i * 4..i * 4 + 4].copy_from_slice(j);
            }
            let d_n = dirty.len().min(max_dirty);
            let d_slice = std::slice::from_raw_parts_mut(out_dirty_ptr, d_n * 2);
            for (i, &(idx, val)) in dirty.iter().take(d_n).enumerate() {
                d_slice[i * 2] = idx;
                d_slice[i * 2 + 1] = val;
            }
            let c_slice = std::slice::from_raw_parts_mut(out_counts_ptr, 2);
            c_slice[0] = j_n as u32;
            c_slice[1] = d_n as u32;
        }
        if dirty.len() > max_dirty || jobs.len() > max_jobs {
            -3
        } else {
            0
        }
    })
}

#[no_mangle]
pub extern "C" fn pager_touch_bitset(touch_ptr: *const u32, touch_words: usize, frame_num: u32) {
    if touch_ptr.is_null() || touch_words == 0 {
        return;
    }
    let words = unsafe { std::slice::from_raw_parts(touch_ptr, touch_words) };
    PAGER.with(|cell| {
        if let Some(pager) = cell.borrow_mut().as_mut() {
            pager.touch_bitset(words, frame_num);
        }
    });
}

#[no_mangle]
pub extern "C" fn pager_process_requests(
    req_ptr: *const u32,
    req_count: usize,
    max_pages: usize,
    frame_num: u32,
    out_jobs_ptr: *mut u32,
    max_jobs: usize,
    out_dirty_ptr: *mut u32,
    max_dirty: usize,
    out_counts_ptr: *mut u32, // [job_count, dirty_count]
) -> i32 {
    if req_ptr.is_null() || out_jobs_ptr.is_null() || out_dirty_ptr.is_null() || out_counts_ptr.is_null() {
        return -1;
    }
    let reqs = unsafe { std::slice::from_raw_parts(req_ptr, req_count * 2) };
    PAGER.with(|cell| {
        let mut borrow = cell.borrow_mut();
        let Some(pager) = borrow.as_mut() else {
            return -2;
        };
        let mut jobs: Vec<[u32; 4]> = Vec::with_capacity(max_pages.min(max_jobs));
        let mut dirty: Vec<(u32, u32)> = Vec::with_capacity((max_pages * 3).min(max_dirty));
        pager.process_requests(reqs, req_count, max_pages.min(max_jobs), frame_num, &mut jobs, &mut dirty);
        unsafe {
            let j_n = jobs.len().min(max_jobs);
            let j_slice = std::slice::from_raw_parts_mut(out_jobs_ptr, j_n * 4);
            for (i, j) in jobs.iter().take(j_n).enumerate() {
                j_slice[i * 4..i * 4 + 4].copy_from_slice(j);
            }
            let d_n = dirty.len().min(max_dirty);
            let d_slice = std::slice::from_raw_parts_mut(out_dirty_ptr, d_n * 2);
            for (i, &(idx, val)) in dirty.iter().take(d_n).enumerate() {
                d_slice[i * 2] = idx;
                d_slice[i * 2 + 1] = val;
            }
            let c_slice = std::slice::from_raw_parts_mut(out_counts_ptr, 2);
            c_slice[0] = j_n as u32;
            c_slice[1] = d_n as u32;
        }
        if dirty.len() > max_dirty || jobs.len() > max_jobs {
            -3
        } else {
            0
        }
    })
}

#[no_mangle]
pub extern "C" fn pager_reserve_node(
    node_id: usize,
    frame_num: u32,
    out_job_ptr: *mut u32,
    out_dirty_ptr: *mut u32,
    max_dirty: usize,
    out_dirty_count_ptr: *mut u32,
) -> i32 {
    if out_job_ptr.is_null() || out_dirty_ptr.is_null() || out_dirty_count_ptr.is_null() {
        return -1;
    }
    PAGER.with(|cell| {
        let mut borrow = cell.borrow_mut();
        let Some(pager) = borrow.as_mut() else { return -2 };
        let mut dirty: Vec<(u32, u32)> = Vec::new();
        let Some(job) = pager.reserve_node(node_id, frame_num, &mut dirty) else {
            return -4;
        };
        unsafe {
            std::slice::from_raw_parts_mut(out_job_ptr, 4).copy_from_slice(&job);
            let d_n = dirty.len().min(max_dirty);
            let d_slice = std::slice::from_raw_parts_mut(out_dirty_ptr, d_n * 2);
            for (i, &(idx, val)) in dirty.iter().take(d_n).enumerate() {
                d_slice[i * 2] = idx;
                d_slice[i * 2 + 1] = val;
            }
            *out_dirty_count_ptr = d_n as u32;
        }
        0
    })
}

#[no_mangle]
pub extern "C" fn pager_publish_node(
    node_id: usize,
    frame_num: u32,
    out_dirty_pair_ptr: *mut u32,
) -> i32 {
    if out_dirty_pair_ptr.is_null() {
        return -1;
    }
    PAGER.with(|cell| {
        let mut borrow = cell.borrow_mut();
        let Some(pager) = borrow.as_mut() else { return -2 };
        let Some((idx, val)) = pager.publish_node(node_id, frame_num) else {
            return -4;
        };
        unsafe {
            let s = std::slice::from_raw_parts_mut(out_dirty_pair_ptr, 2);
            s[0] = idx;
            s[1] = val;
        }
        0
    })
}

#[no_mangle]
pub extern "C" fn pager_cancel_node(node_id: usize) -> i32 {
    PAGER.with(|cell| {
        let mut borrow = cell.borrow_mut();
        let Some(pager) = borrow.as_mut() else { return -2 };
        if pager.cancel_node(node_id) { 0 } else { -4 }
    })
}

#[no_mangle]
pub extern "C" fn pager_stats(out_ptr: *mut u32) -> i32 {
    if out_ptr.is_null() {
        return -1;
    }
    PAGER.with(|cell| {
        let borrow = cell.borrow();
        let Some(pager) = borrow.as_ref() else {
            return -2;
        };
        unsafe {
            let s = std::slice::from_raw_parts_mut(out_ptr, 4);
            s[0] = pager.cached_pages;
            s[1] = pager.paged_in_total;
            s[2] = pager.evicted_total;
            s[3] = pager.free_stack.len() as u32;
        }
        0
    })
}
