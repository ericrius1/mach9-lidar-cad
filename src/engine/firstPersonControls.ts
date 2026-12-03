import { CadCamera } from './camera';
import { clamp, type Vec3 } from './math';

export type MovementMode = 'orbit' | 'walk' | 'fly';

export interface WorldGroundQuery {
  /** Returns ground surface elevation Z (meters) at horizontal world (x, y). */
  heightAt(x: number, y: number): number;
}

const WALK_CFG = {
  walkSpeed: 5.2,
  runSpeed: 12.0,
  eyeHeight: 1.68,
  accel: 12.0,
  decel: 14.0,
  jumpVel: 5.4,
  jumpHoldGravityScale: 0.38,
  jumpHoldMaxS: 0.28,
  gravity: 16.5,
  bobWalkAmp: 0.022,
  bobRunAmp: 0.044,
  dipScale: 0.018,
  dipMax: 0.12,
};

const FLY_CFG = {
  startSpeed: 4.5,
  cruiseSpeed: 26.0,
  boostSpeed: 88.0,
  cruiseRampS: 3.2,
  boostRampS: 2.8,
  decelRampS: 1.4,
  accel: 3.4,
  coastSlow: 5.0,
  coastFast: 1.6,
  fovKickCruise: 0.05,
  fovKickBoost: 0.22,
};

const REDUCED_MOTION =
  typeof matchMedia === 'function' && matchMedia('(prefers-reduced-motion: reduce)').matches;

/**
 * Earth-Style First-Person Walk & Fly Controller (Z-Up Engineering Coordinates).
 *
 * Mirrors the locomotion feel of Eric's World/Earth (`camera/controls.ts`):
 * - Spawn right inside the photo at exact capture eye pose (`position = [0,0,eye]`, looking +Y)
 * - Click canvas for Pointer Lock mouse-look (`Esc` releases), or drag-to-look without lock
 * - Walk mode: WASD/Arrows (`5.2 m/s`, `Shift` runs `12 m/s`), Space jump (hold for higher),
 *   bilinear heightfield ground collision, subtle stride bob + landing dip
 * - Fly mode: double-tap Space, hold Q, or press F to launch into smooth progressive-throttle
 *   flight (`4.5 -> 26 -> 88 m/s` boost with gentle coast + speed FOV kick); E descends and
 *   softly lands back on foot near the ground
 * - Mobile touch: left-thumb virtual joystick (ring + knob) + right-screen look drag
 */
export class FirstPersonController {
  mode: MovementMode = 'orbit';
  eyePos: Vec3 = [0, 0, WALK_CFG.eyeHeight];
  /** Radians around +Z: 0 = looking +Y (straight into the photo), +PI/2 = +X (right) */
  lookYaw = 0;
  /** Radians above horizontal: clamped to [-1.46, +1.46] */
  lookPitch = 0;
  baseFovRad = (54 * Math.PI) / 180;
  pointerLocked = false;

  private keys = new Set<string>();
  private vel: Vec3 = [0, 0, 0];
  private vz = 0;
  private inAir = false;
  private jumpHoldT = 0;
  private spaceHeld = false;
  private lastSpaceTapMs = 0;
  private cruiseT = 0;
  private boostT = 0;
  private bobPhase = 0;
  private landDip = 0;
  private armedForLand = false;
  private fovKick = 0;

  private ground: WorldGroundQuery | null = null;
  private onModeChange?: (mode: MovementMode) => void;

  // Non-locked drag look state
  private dragLookActive = false;
  private dragPointerId = -1;
  private lastDragX = 0;
  private lastDragY = 0;

  // Mobile virtual left-thumb stick + right-side look + 2-finger pinch dolly/pan state
  private stickTouchId = -1;
  private stickOriginX = 0;
  private stickOriginY = 0;
  private stickX = 0; // -1..1 right
  private stickY = 0; // -1..1 forward
  private lookTouchId = -1;
  private lookTouchX = 0;
  private lookTouchY = 0;
  private fpPinchActive = false;
  private fpPinchDist = 0;
  private fpPinchMidX = 0;
  private fpPinchMidY = 0;
  private stickEl: HTMLDivElement | null = null;
  private stickKnobEl: HTMLDivElement | null = null;

  private readonly canvas: HTMLCanvasElement;
  private readonly camera: CadCamera;

  constructor(
    canvas: HTMLCanvasElement,
    camera: CadCamera,
    onModeChange?: (mode: MovementMode) => void,
  ) {
    this.canvas = canvas;
    this.camera = camera;
    this.onModeChange = onModeChange;
    this.attachEvents();
  }

  setGround(ground: WorldGroundQuery | null): void {
    this.ground = ground;
  }

  /**
   * Place the player at a first-person spawn pose (e.g. inside an uploaded photo at exact
   * capture position looking straight into the picture!) and activate Walk or Fly mode.
   */
  spawnAt(
    pos: Vec3,
    yawRad = 0,
    pitchRad = 0,
    fovRad = (54 * Math.PI) / 180,
    mode: 'walk' | 'fly' = 'walk',
  ): void {
    this.eyePos = [pos[0], pos[1], pos[2]];
    this.lookYaw = yawRad;
    this.lookPitch = clamp(pitchRad, -1.45, 1.45);
    this.baseFovRad = fovRad;
    this.vel = [0, 0, 0];
    this.vz = 0;
    this.inAir = false;
    this.cruiseT = 0;
    this.boostT = 0;
    this.fovKick = 0;
    this.landDip = 0;
    this.armedForLand = mode === 'fly';
    this.setMode(mode);
    this.syncToCamera();
  }

  /** Enter First-Person seamlessly from the current Orbit camera eye position & look vector. */
  enterFromOrbit(mode: 'walk' | 'fly' = 'walk'): void {
    const { eye, forward } = this.camera.getBasis();
    const yaw = Math.atan2(forward[0], forward[1]); // 0 = +Y, +PI/2 = +X
    const pitch = Math.asin(clamp(forward[2], -0.99, 0.99));
    let startPos: Vec3 = [eye[0], eye[1], eye[2]];
    if (mode === 'walk' && this.ground) {
      const gh = this.ground.heightAt(startPos[0], startPos[1]);
      if (startPos[2] - gh < 6.0) {
        startPos[2] = Math.max(startPos[2], gh + WALK_CFG.eyeHeight);
      } else {
        mode = 'fly'; // High in the sky -> start flying!
      }
    }
    this.spawnAt(startPos, yaw, pitch, this.camera.fovRad, mode);
  }

  /** Return cleanly to Orbit controls centered a comfortable distance ahead of the player. */
  exitToOrbit(): void {
    if (this.mode === 'orbit') return;
    if (document.pointerLockElement === this.canvas) {
      document.exitPointerLock?.();
    }
    const fwd = this.getForwardVec();
    const dist = 18.0;
    this.camera.target = [
      this.eyePos[0] + fwd[0] * dist,
      this.eyePos[1] + fwd[1] * dist,
      this.eyePos[2] + fwd[2] * dist,
    ];
    // Convert FP forward to CadCamera spherical yaw/pitch (CadCamera eye = target + dir * dist)
    const dx = this.eyePos[0] - this.camera.target[0];
    const dy = this.eyePos[1] - this.camera.target[1];
    const dz = this.eyePos[2] - this.camera.target[2];
    this.camera.distance = Math.max(2.0, Math.hypot(dx, dy, dz));
    this.camera.yaw = Math.atan2(dy, dx);
    this.camera.pitch = Math.asin(clamp(dz / this.camera.distance, -0.98, 0.98));
    this.camera.fovRad = this.baseFovRad;
    this.setMode('orbit');
  }

  setMode(mode: MovementMode): void {
    if (this.mode === mode) return;
    this.mode = mode;
    if (mode === 'orbit') {
      this.keys.clear();
      this.hideTouchStick();
      if (document.pointerLockElement === this.canvas) {
        document.exitPointerLock?.();
      }
    } else if (mode === 'fly') {
      this.inAir = true;
      this.armedForLand = false;
    } else {
      this.armedForLand = false;
    }
    this.onModeChange?.(mode);
  }

  toggleWalkFly(): void {
    if (this.mode === 'orbit') {
      this.enterFromOrbit('walk');
    } else if (this.mode === 'walk') {
      this.vz = Math.max(this.vz, 3.8);
      this.setMode('fly');
    } else {
      this.setMode('walk');
    }
  }

  isActive(): boolean {
    return this.mode !== 'orbit';
  }

  getForwardVec(): Vec3 {
    const cp = Math.cos(this.lookPitch);
    return [Math.sin(this.lookYaw) * cp, Math.cos(this.lookYaw) * cp, Math.sin(this.lookPitch)];
  }

  getSpeedMps(): number {
    return Math.hypot(this.vel[0], this.vel[1], this.vel[2]);
  }

  /** Step Earth-style walk/fly physics once per animation frame (`dt` in seconds). */
  step(rawDt: number): void {
    if (this.mode === 'orbit') return;
    const dt = clamp(rawDt, 0.001, 0.05);

    // Gather horizontal move input (WASD + Arrows + Mobile Virtual Stick)
    let moveFwd = 0;
    let moveRight = 0;
    if (this.keys.has('KeyW') || this.keys.has('ArrowUp')) moveFwd += 1;
    if (this.keys.has('KeyS') || this.keys.has('ArrowDown')) moveFwd -= 1;
    if (this.keys.has('KeyD') || this.keys.has('ArrowRight')) moveRight += 1;
    if (this.keys.has('KeyA') || this.keys.has('ArrowLeft')) moveRight -= 1;
    moveFwd += this.stickY;
    moveRight += this.stickX;
    const mag = Math.hypot(moveFwd, moveRight);
    if (mag > 1) {
      moveFwd /= mag;
      moveRight /= mag;
    }
    const moving = mag > 0.05;
    const shiftHeld = this.keys.has('ShiftLeft') || this.keys.has('ShiftRight');
    const upHeld = this.keys.has('KeyQ');
    const downHeld = this.keys.has('KeyE') || this.keys.has('KeyC');

    // Horizontal basis vectors in Z-up
    const sinY = Math.sin(this.lookYaw);
    const cosY = Math.cos(this.lookYaw);
    const fwdFlatX = sinY;
    const fwdFlatY = cosY;
    const rightX = cosY;
    const rightY = -sinY;

    const groundZ = this.ground ? this.ground.heightAt(this.eyePos[0], this.eyePos[1]) : 0;

    if (this.mode === 'walk') {
      // Holding Q launches into flight (Earth binding!)
      if (upHeld) {
        this.vz = 5.5;
        this.setMode('fly');
      } else {
        const targetSpeed = shiftHeld ? WALK_CFG.runSpeed : WALK_CFG.walkSpeed;
        const wishX = (fwdFlatX * moveFwd + rightX * moveRight) * targetSpeed;
        const wishY = (fwdFlatY * moveFwd + rightY * moveRight) * targetSpeed;
        const rate = moving ? WALK_CFG.accel : WALK_CFG.decel;
        const k = 1 - Math.exp(-rate * dt);
        this.vel[0] += (wishX - this.vel[0]) * k;
        this.vel[1] += (wishY - this.vel[1]) * k;

        this.eyePos[0] += this.vel[0] * dt;
        this.eyePos[1] += this.vel[1] * dt;

        // Vertical jump + gravity + ground heightfield follow
        const targetGroundZ = this.ground ? this.ground.heightAt(this.eyePos[0], this.eyePos[1]) : 0;
        const minEyeZ = targetGroundZ + WALK_CFG.eyeHeight;

        if (this.inAir) {
          let g = WALK_CFG.gravity;
          if (this.spaceHeld && this.vz > 0 && this.jumpHoldT < WALK_CFG.jumpHoldMaxS) {
            g *= WALK_CFG.jumpHoldGravityScale;
            this.jumpHoldT += dt;
          }
          this.vz -= g * dt;
          this.eyePos[2] += this.vz * dt;
          if (this.eyePos[2] <= minEyeZ) {
            const impact = Math.max(0, -this.vz);
            this.eyePos[2] = minEyeZ;
            this.vz = 0;
            this.inAir = false;
            if (!REDUCED_MOTION) {
              this.landDip = Math.min(WALK_CFG.dipMax, impact * WALK_CFG.dipScale);
            }
          }
        } else {
          // Smoothly step up/down terrain slopes & stairs
          const stepK = 1 - Math.exp(-16 * dt);
          this.eyePos[2] += (minEyeZ - this.eyePos[2]) * stepK;
          this.vz = 0;
        }

        // Stride head-bob + landing dip recovery
        const horizSpeed = Math.hypot(this.vel[0], this.vel[1]);
        if (!this.inAir && horizSpeed > 0.35 && !REDUCED_MOTION) {
          this.bobPhase += dt * (shiftHeld ? 12.5 : 8.8);
        }
        this.landDip *= Math.exp(-10 * dt);
        this.fovKick += ((shiftHeld && moving ? 0.045 : 0) - this.fovKick) * (1 - Math.exp(-6 * dt));
      }
    }

    if (this.mode === 'fly') {
      // Progressive Earth flight throttle: gentle 4.5 m/s start -> 26 m/s cruise -> 88 m/s boost!
      if (moving || upHeld || downHeld) {
        this.cruiseT = Math.min(1, this.cruiseT + dt / FLY_CFG.cruiseRampS);
      } else {
        this.cruiseT = Math.max(0, this.cruiseT - dt / FLY_CFG.decelRampS);
      }
      if (shiftHeld && (moving || upHeld || downHeld)) {
        this.boostT = Math.min(1, this.boostT + dt / FLY_CFG.boostRampS);
      } else {
        this.boostT = Math.max(0, this.boostT - dt / FLY_CFG.decelRampS);
      }

      const cruiseSpeed = FLY_CFG.startSpeed + (FLY_CFG.cruiseSpeed - FLY_CFG.startSpeed) * (this.cruiseT * this.cruiseT);
      const topSpeed = cruiseSpeed + (FLY_CFG.boostSpeed - FLY_CFG.cruiseSpeed) * (this.boostT * this.boostT);

      const fwd = this.getForwardVec();
      let wishX = (fwd[0] * moveFwd + rightX * moveRight) * topSpeed;
      let wishY = (fwd[1] * moveFwd + rightY * moveRight) * topSpeed;
      let wishZ = fwd[2] * moveFwd * topSpeed;
      if (upHeld || this.spaceHeld) wishZ += topSpeed * 0.62;
      if (downHeld) wishZ -= topSpeed * 0.62;

      const anyInput = moving || upHeld || downHeld || this.spaceHeld;
      const curSpd = Math.hypot(this.vel[0], this.vel[1], this.vel[2]);
      const rate = anyInput
        ? FLY_CFG.accel
        : curSpd > 14
          ? FLY_CFG.coastFast
          : FLY_CFG.coastSlow;
      const k = 1 - Math.exp(-rate * dt);
      this.vel[0] += (wishX - this.vel[0]) * k;
      this.vel[1] += (wishY - this.vel[1]) * k;
      this.vel[2] += (wishZ - this.vel[2]) * k;

      this.eyePos[0] += this.vel[0] * dt;
      this.eyePos[1] += this.vel[1] * dt;
      this.eyePos[2] += this.vel[2] * dt;

      const agl = this.eyePos[2] - groundZ;
      if (agl > 4.2) this.armedForLand = true;
      // Softly land onto feet when descending to the ground!
      if ((this.armedForLand && agl < 2.2 && this.vel[2] < -0.5) || (downHeld && agl < 2.1)) {
        this.eyePos[2] = Math.max(this.eyePos[2], groundZ + WALK_CFG.eyeHeight);
        this.vz = Math.min(0, this.vel[2]);
        this.inAir = false;
        this.setMode('walk');
      } else if (this.eyePos[2] < groundZ + 0.85) {
        this.eyePos[2] = groundZ + 0.85;
        if (this.vel[2] < 0) this.vel[2] = 0;
      }

      const targetKick =
        this.cruiseT * FLY_CFG.fovKickCruise + this.boostT * this.boostT * FLY_CFG.fovKickBoost;
      this.fovKick += (targetKick - this.fovKick) * (1 - Math.exp(-5 * dt));
      this.landDip *= Math.exp(-10 * dt);
    }

    // Clamp world bounds politely so player stays inside the 5.0B octree sphere
    this.eyePos[0] = clamp(this.eyePos[0], -230, 230);
    this.eyePos[1] = clamp(this.eyePos[1], -230, 230);
    this.eyePos[2] = clamp(this.eyePos[2], -30, 180);

    this.syncToCamera();
  }

  /** Push exact First-Person eye pose + view vector + dynamic FOV into `CadCamera`. */
  syncToCamera(): void {
    if (this.mode === 'orbit') return;
    const horizSpeed = Math.hypot(this.vel[0], this.vel[1]);
    const bobAmp =
      this.mode === 'walk' && !this.inAir && !REDUCED_MOTION
        ? Math.min(1, horizSpeed / WALK_CFG.walkSpeed) *
          (horizSpeed > WALK_CFG.walkSpeed * 1.3 ? WALK_CFG.bobRunAmp : WALK_CFG.bobWalkAmp)
        : 0;
    const eyeZ = this.eyePos[2] + Math.sin(this.bobPhase) * bobAmp - this.landDip;
    const eye: Vec3 = [this.eyePos[0], this.eyePos[1], eyeZ];
    const fwd = this.getForwardVec();

    // Place CadCamera target 1.0 m ahead of eye so getEyePosition() returns `eye` bit-identically!
    const dist = 1.0;
    this.camera.projection = 'perspective';
    this.camera.distance = dist;
    this.camera.target = [eye[0] + fwd[0] * dist, eye[1] + fwd[1] * dist, eye[2] + fwd[2] * dist];
    this.camera.yaw = Math.atan2(-fwd[1], -fwd[0]);
    this.camera.pitch = Math.asin(clamp(-fwd[2], -0.995, 0.995));
    this.camera.fovRad = clamp(this.baseFovRad + this.fovKick, 0.45, 1.75);
  }

  private attachEvents(): void {
    window.addEventListener('keydown', this.onKeyDown);
    window.addEventListener('keyup', this.onKeyUp);
    window.addEventListener('blur', this.onBlur);
    document.addEventListener('pointerlockchange', this.onPointerLockChange);
    window.addEventListener('mousemove', this.onMouseMove);
    this.canvas.addEventListener('pointerdown', this.onPointerDown);
    window.addEventListener('pointermove', this.onPointerMove);
    window.addEventListener('pointerup', this.onPointerUp);
    this.canvas.addEventListener('touchstart', this.onTouchStart, { passive: false });
    this.canvas.addEventListener('touchmove', this.onTouchMove, { passive: false });
    this.canvas.addEventListener('touchend', this.onTouchEnd);
    this.canvas.addEventListener('touchcancel', this.onTouchEnd);
    this.canvas.addEventListener('wheel', this.onWheel, { passive: false });
  }

  dispose(): void {
    window.removeEventListener('keydown', this.onKeyDown);
    window.removeEventListener('keyup', this.onKeyUp);
    window.removeEventListener('blur', this.onBlur);
    document.removeEventListener('pointerlockchange', this.onPointerLockChange);
    window.removeEventListener('mousemove', this.onMouseMove);
    this.canvas.removeEventListener('pointerdown', this.onPointerDown);
    window.removeEventListener('pointermove', this.onPointerMove);
    window.removeEventListener('pointerup', this.onPointerUp);
    this.canvas.removeEventListener('touchstart', this.onTouchStart);
    this.canvas.removeEventListener('touchmove', this.onTouchMove);
    this.canvas.removeEventListener('touchend', this.onTouchEnd);
    this.canvas.removeEventListener('touchcancel', this.onTouchEnd);
    this.canvas.removeEventListener('wheel', this.onWheel);
    this.stickEl?.remove();
  }

  private onBlur = (): void => {
    this.keys.clear();
    this.spaceHeld = false;
    this.dragLookActive = false;
  };

  private onPointerLockChange = (): void => {
    this.pointerLocked = document.pointerLockElement === this.canvas;
  };

  private onKeyDown = (e: KeyboardEvent): void => {
    const tag = (e.target as HTMLElement | null)?.tagName;
    if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') return;

    if (this.mode === 'orbit') return;

    if (
      e.code === 'Space' ||
      e.code === 'ArrowUp' ||
      e.code === 'ArrowDown' ||
      e.code === 'ArrowLeft' ||
      e.code === 'ArrowRight'
    ) {
      e.preventDefault();
    }

    if (e.code === 'KeyF' && !e.repeat) {
      this.toggleWalkFly();
      return;
    }

    if (e.code === 'Space' && !e.repeat) {
      this.spaceHeld = true;
      const now = performance.now();
      if (now - this.lastSpaceTapMs < 360) {
        // Double-tap Space -> toggle Fly/Walk like Earth!
        this.lastSpaceTapMs = 0;
        if (this.mode === 'walk') {
          this.vz = 5.0;
          this.setMode('fly');
        } else {
          this.setMode('walk');
        }
      } else {
        this.lastSpaceTapMs = now;
        if (this.mode === 'walk' && !this.inAir) {
          this.vz = WALK_CFG.jumpVel;
          this.inAir = true;
          this.jumpHoldT = 0;
        }
      }
    }

    this.keys.add(e.code);
  };

  private onKeyUp = (e: KeyboardEvent): void => {
    this.keys.delete(e.code);
    if (e.code === 'Space') this.spaceHeld = false;
  };

  private onMouseMove = (e: MouseEvent): void => {
    if (this.mode === 'orbit' || !this.pointerLocked) return;
    const sens = 0.0022;
    this.lookYaw += e.movementX * sens;
    this.lookPitch = clamp(this.lookPitch - e.movementY * sens, -1.46, 1.46);
  };

  private onPointerDown = (e: PointerEvent): void => {
    if (this.mode === 'orbit' || e.pointerType === 'touch') return;
    if (e.button === 0) {
      // Request Pointer Lock on direct canvas click (smooth FPS mouse-look!), plus fallback drag look
      if (!this.pointerLocked && this.canvas.requestPointerLock) {
        try {
          const maybePromise = this.canvas.requestPointerLock() as unknown as Promise<void> | undefined;
          maybePromise?.catch?.(() => {});
        } catch {
          // Headless or sandboxed iframes fall back cleanly to drag-look
        }
      }
      this.dragLookActive = true;
      this.dragPointerId = e.pointerId;
      this.lastDragX = e.clientX;
      this.lastDragY = e.clientY;
    }
  };

  private onPointerMove = (e: PointerEvent): void => {
    if (this.mode === 'orbit' || this.pointerLocked || !this.dragLookActive || e.pointerId !== this.dragPointerId) {
      return;
    }
    const dx = e.clientX - this.lastDragX;
    const dy = e.clientY - this.lastDragY;
    this.lastDragX = e.clientX;
    this.lastDragY = e.clientY;
    const sens = 0.0038;
    this.lookYaw += dx * sens;
    this.lookPitch = clamp(this.lookPitch - dy * sens, -1.46, 1.46);
  };

  private onPointerUp = (e: PointerEvent): void => {
    if (e.pointerId === this.dragPointerId) {
      this.dragLookActive = false;
      this.dragPointerId = -1;
    }
  };

  private onWheel = (e: WheelEvent): void => {
    if (this.mode === 'orbit') return;
    e.preventDefault();
    // Mouse wheel / trackpad pinch smoothly dollies forward/back along look ray!
    const fwd = this.getForwardVec();
    const scale = e.ctrlKey ? 0.045 : 0.015;
    const step = clamp(-e.deltaY * scale, -8.0, 8.0);
    this.eyePos[0] = clamp(this.eyePos[0] + fwd[0] * step, -210, 210);
    this.eyePos[1] = clamp(this.eyePos[1] + fwd[1] * step, -210, 210);
    this.eyePos[2] = clamp(this.eyePos[2] + fwd[2] * step, -30, 180);
    this.syncToCamera();
  };

  private onTouchStart = (e: TouchEvent): void => {
    if (this.mode === 'orbit') return;
    e.preventDefault();
    if (e.touches.length >= 2) {
      // 2-finger gesture always takes priority: THREE.OrbitControls-style pinch dolly + 2-finger pan!
      this.stickTouchId = -1;
      this.stickX = 0;
      this.stickY = 0;
      this.lookTouchId = -1;
      this.hideTouchStick();
      const t0 = e.touches[0];
      const t1 = e.touches[1];
      this.fpPinchActive = true;
      this.fpPinchDist = Math.hypot(t1.clientX - t0.clientX, t1.clientY - t0.clientY);
      this.fpPinchMidX = (t0.clientX + t1.clientX) * 0.5;
      this.fpPinchMidY = (t0.clientY + t1.clientY) * 0.5;
      return;
    }

    this.fpPinchActive = false;
    const rect = this.canvas.getBoundingClientRect();
    for (let i = 0; i < e.changedTouches.length; i++) {
      const t = e.changedTouches[i];
      const relX = t.clientX - rect.left;
      if (relX < rect.width * 0.35 && this.stickTouchId === -1) {
        this.stickTouchId = t.identifier;
        this.stickOriginX = t.clientX;
        this.stickOriginY = t.clientY;
        this.stickX = 0;
        this.stickY = 0;
        this.showTouchStick(t.clientX, t.clientY);
      } else if (this.lookTouchId === -1) {
        this.lookTouchId = t.identifier;
        this.lookTouchX = t.clientX;
        this.lookTouchY = t.clientY;
      }
    }
  };

  private onTouchMove = (e: TouchEvent): void => {
    if (this.mode === 'orbit') return;
    e.preventDefault();
    if (e.touches.length >= 2) {
      const t0 = e.touches[0];
      const t1 = e.touches[1];
      const dist = Math.hypot(t1.clientX - t0.clientX, t1.clientY - t0.clientY);
      const midX = (t0.clientX + t1.clientX) * 0.5;
      const midY = (t0.clientY + t1.clientY) * 0.5;
      if (!this.fpPinchActive) {
        this.fpPinchActive = true;
        this.fpPinchDist = dist;
        this.fpPinchMidX = midX;
        this.fpPinchMidY = midY;
        return;
      }
      const fwd = this.getForwardVec();
      // Pinch apart -> dolly forward into the world; pinch together -> dolly backward!
      if (this.fpPinchDist > 4 && dist > 4) {
        const dollyM = clamp(Math.log(dist / this.fpPinchDist) * 18.0, -6.0, 6.0);
        this.eyePos[0] += fwd[0] * dollyM;
        this.eyePos[1] += fwd[1] * dollyM;
        this.eyePos[2] += fwd[2] * dollyM;
      }
      // 2-finger screen-space pan (matches OrbitControls TOUCH.DOLLY_PAN!)
      const panDx = midX - this.fpPinchMidX;
      const panDy = midY - this.fpPinchMidY;
      if (Math.abs(panDx) + Math.abs(panDy) > 0.2) {
        const { right, up } = this.camera.getBasis();
        const rectH = Math.max(1, this.canvas.getBoundingClientRect().height);
        const unitsPerPx = (2 * Math.tan(this.baseFovRad * 0.5) * 12.0) / rectH;
        this.eyePos[0] += (-panDx * right[0] + panDy * up[0]) * unitsPerPx;
        this.eyePos[1] += (-panDx * right[1] + panDy * up[1]) * unitsPerPx;
        this.eyePos[2] += (-panDx * right[2] + panDy * up[2]) * unitsPerPx;
      }
      this.eyePos[0] = clamp(this.eyePos[0], -210, 210);
      this.eyePos[1] = clamp(this.eyePos[1], -210, 210);
      this.eyePos[2] = clamp(this.eyePos[2], -30, 180);
      this.fpPinchDist = dist;
      this.fpPinchMidX = midX;
      this.fpPinchMidY = midY;
      this.syncToCamera();
      return;
    }

    const ring = 52;
    for (let i = 0; i < e.changedTouches.length; i++) {
      const t = e.changedTouches[i];
      if (t.identifier === this.stickTouchId) {
        const dx = t.clientX - this.stickOriginX;
        const dy = t.clientY - this.stickOriginY;
        const d = Math.hypot(dx, dy);
        const clamped = Math.min(d, ring);
        const nx = d > 1 ? (dx / d) * (clamped / ring) : 0;
        const ny = d > 1 ? (dy / d) * (clamped / ring) : 0;
        this.stickX = nx;
        this.stickY = -ny;
        this.updateTouchStick(nx * ring, ny * ring);
      } else if (t.identifier === this.lookTouchId) {
        const dx = t.clientX - this.lookTouchX;
        const dy = t.clientY - this.lookTouchY;
        this.lookTouchX = t.clientX;
        this.lookTouchY = t.clientY;
        this.lookYaw += dx * 0.0055;
        this.lookPitch = clamp(this.lookPitch - dy * 0.0048, -1.46, 1.46);
      }
    }
  };

  private onTouchEnd = (e: TouchEvent): void => {
    if (this.fpPinchActive) {
      if (e.touches.length >= 2) {
        const t0 = e.touches[0];
        const t1 = e.touches[1];
        this.fpPinchDist = Math.hypot(t1.clientX - t0.clientX, t1.clientY - t0.clientY);
        this.fpPinchMidX = (t0.clientX + t1.clientX) * 0.5;
        this.fpPinchMidY = (t0.clientY + t1.clientY) * 0.5;
      } else {
        this.fpPinchActive = false;
        if (e.touches.length === 1) {
          // Smooth handoff to remaining finger with zero snap
          const rem = e.touches[0];
          this.lookTouchId = rem.identifier;
          this.lookTouchX = rem.clientX;
          this.lookTouchY = rem.clientY;
        }
      }
      return;
    }

    for (let i = 0; i < e.changedTouches.length; i++) {
      const t = e.changedTouches[i];
      if (t.identifier === this.stickTouchId) {
        this.stickTouchId = -1;
        this.stickX = 0;
        this.stickY = 0;
        this.hideTouchStick();
      }
      if (t.identifier === this.lookTouchId) {
        this.lookTouchId = -1;
      }
    }
  };

  private showTouchStick(x: number, y: number): void {
    if (!this.stickEl) {
      const ring = document.createElement('div');
      ring.style.cssText =
        'position:fixed;width:104px;height:104px;border-radius:50%;border:2px solid rgba(125,211,252,0.55);background:rgba(15,23,42,0.32);pointer-events:none;z-index:80;transform:translate(-50%,-50%);backdrop-filter:blur(4px);';
      const knob = document.createElement('div');
      knob.style.cssText =
        'position:absolute;left:50%;top:50%;width:38px;height:38px;border-radius:50%;background:rgba(56,189,248,0.72);transform:translate(-50%,-50%);box-shadow:0 0 14px rgba(56,189,248,0.45);';
      ring.appendChild(knob);
      document.body.appendChild(ring);
      this.stickEl = ring;
      this.stickKnobEl = knob;
    }
    this.stickEl.style.display = 'block';
    this.stickEl.style.left = `${x}px`;
    this.stickEl.style.top = `${y}px`;
    this.updateTouchStick(0, 0);
  }

  private updateTouchStick(dx: number, dy: number): void {
    if (!this.stickKnobEl) return;
    this.stickKnobEl.style.transform = `translate(calc(-50% + ${dx}px), calc(-50% + ${dy}px))`;
  }

  private hideTouchStick(): void {
    if (this.stickEl) this.stickEl.style.display = 'none';
  }
}
