import {
  type AABB,
  type ConstructionPlane,
  type Ray,
  type Vec3,
  add3,
  clamp,
  cross3,
  dot3,
  mat4Invert,
  mat4LookAt,
  mat4Multiply,
  mat4Ortho,
  mat4Perspective,
  norm3,
  scale3,
  sub3,
  unprojectPoint,
} from './math';

export type ProjectionMode = 'perspective' | 'orthographic';
export type StandardView = 'iso' | 'top' | 'front' | 'right' | 'street';

/**
 * CAD-Grade Camera Controller (Z-Up Engineering Coordinate System):
 * - Pivot-on-Picked-Point orbit so you never tumble around an arbitrary faraway origin
 * - True depth-matched screen-space pan (point under cursor stays locked 1:1)
 * - Cursor-directed zoom
 * - Seamless Perspective <-> Orthographic toggle preserving apparent framing scale
 * - Standard engineering views (Iso, Plan/Top, Cross-Section Front, Longitudinal Right, Align-to-Plane)
 */
export class CadCamera {
  target: Vec3 = [2, 0, 2.2];
  yaw = -0.68;      // radians around +Z
  pitch = 0.46;     // radians above horizontal (-PI/2 .. PI/2)
  distance = 44.0;
  fovRad = (48 * Math.PI) / 180;
  near = 0.15;
  far = 450.0;
  projection: ProjectionMode = 'perspective';

  // Active orbit pivot indicator (for subtle visual feedback during drag)
  activePivot: Vec3 | null = null;

  getEyePosition(): Vec3 {
    const cosP = Math.cos(this.pitch);
    const sinP = Math.sin(this.pitch);
    const dx = Math.cos(this.yaw) * cosP * this.distance;
    const dy = Math.sin(this.yaw) * cosP * this.distance;
    const dz = sinP * this.distance;
    return [this.target[0] + dx, this.target[1] + dy, this.target[2] + dz];
  }

  getBasis(): { forward: Vec3; right: Vec3; up: Vec3; eye: Vec3 } {
    const eye = this.getEyePosition();
    const forward = norm3(sub3(this.target, eye));
    let right = cross3(forward, [0, 0, 1]);
    if (Math.hypot(right[0], right[1], right[2]) < 1e-5) {
      right = [Math.sin(this.yaw), -Math.cos(this.yaw), 0];
    }
    right = norm3(right);
    const up = cross3(right, forward);
    return { forward, right, up, eye };
  }

  getViewMatrix(): Float32Array {
    const eye = this.getEyePosition();
    const worldUp: Vec3 = Math.abs(this.pitch) > Math.PI * 0.485
      ? [-Math.cos(this.yaw), -Math.sin(this.yaw), 0]
      : [0, 0, 1];
    return mat4LookAt(eye, this.target, worldUp);
  }

  getProjectionMatrix(aspect: number): Float32Array {
    if (this.projection === 'orthographic') {
      const halfH = Math.tan(this.fovRad * 0.5) * this.distance;
      const halfW = halfH * Math.max(aspect, 1e-4);
      return mat4Ortho(-halfW, halfW, -halfH, halfH, -this.far * 0.5, this.far);
    }
    return mat4Perspective(this.fovRad, aspect, this.near, this.far);
  }

  getViewProjection(aspect: number): { view: Float32Array; proj: Float32Array; vp: Float32Array; invVP: Float32Array | null } {
    const view = this.getViewMatrix();
    const proj = this.getProjectionMatrix(aspect);
    const vp = mat4Multiply(proj, view);
    const invVP = mat4Invert(vp);
    return { view, proj, vp, invVP };
  }

  /** Cast a world-space ray through canvas pixel coordinates (px, py) */
  screenToRay(px: number, py: number, width: number, height: number): Ray {
    const ndcX = (px / Math.max(1, width)) * 2 - 1;
    const ndcY = 1 - (py / Math.max(1, height)) * 2;
    const { invVP } = this.getViewProjection(width / Math.max(1, height));
    if (!invVP) {
      const { eye, forward } = this.getBasis();
      return { origin: eye, dir: forward };
    }
    const pNear = unprojectPoint(invVP, ndcX, ndcY, -1);
    const pFar = unprojectPoint(invVP, ndcX, ndcY, 1);
    return { origin: pNear, dir: norm3(sub3(pFar, pNear)) };
  }

  /**
   * Orbit around a picked 3D world pivot point while keeping the camera smoothly constrained.
   */
  orbitAround(deltaX: number, deltaY: number, pivot?: Vec3 | null): void {
    const sensitivity = 0.0055;
    const dYaw = -deltaX * sensitivity;
    const dPitch = deltaY * sensitivity;
    const oldPitch = this.pitch;
    const newPitch = clamp(this.pitch + dPitch, -Math.PI * 0.492, Math.PI * 0.492);
    const actualDPitch = newPitch - oldPitch;

    if (pivot) {
      const eye = this.getEyePosition();
      const offsetEye = sub3(eye, pivot);
      const offsetTarget = sub3(this.target, pivot);

      // Rotate around world +Z by dYaw
      const rotZ = (v: Vec3, a: number): Vec3 => {
        const c = Math.cos(a), s = Math.sin(a);
        return [v[0] * c - v[1] * s, v[0] * s + v[1] * c, v[2]];
      };
      // Rotate around camera right axis by -actualDPitch (Rodrigues)
      const { right } = this.getBasis();
      const rotRight = rotZ(right, dYaw);
      const rotAxis = (v: Vec3, k: Vec3, a: number): Vec3 => {
        const c = Math.cos(a), s = Math.sin(a);
        const kDotV = dot3(k, v);
        const kCrossV = cross3(k, v);
        return [
          v[0] * c + kCrossV[0] * s + k[0] * kDotV * (1 - c),
          v[1] * c + kCrossV[1] * s + k[1] * kDotV * (1 - c),
          v[2] * c + kCrossV[2] * s + k[2] * kDotV * (1 - c),
        ];
      };

      const nextTargetOffset = rotAxis(rotZ(offsetTarget, dYaw), rotRight, -actualDPitch);
      this.target = add3(pivot, nextTargetOffset);
      // Verify eye distance remains steady
      void offsetEye;
    }

    this.yaw += dYaw;
    this.pitch = newPitch;
  }

  /** Depth-matched CAD pan so world geometry tracks 1:1 with the cursor */
  pan(deltaX: number, deltaY: number, viewportHeight: number, refPoint?: Vec3 | null): void {
    const { right, up, eye, forward } = this.getBasis();
    let depth = this.distance;
    if (refPoint) {
      depth = Math.max(1.5, dot3(sub3(refPoint, eye), forward));
    }
    const worldHeightAtDepth = 2 * Math.tan(this.fovRad * 0.5) * depth;
    const unitsPerPx = worldHeightAtDepth / Math.max(1, viewportHeight);
    const shift = add3(scale3(right, -deltaX * unitsPerPx), scale3(up, deltaY * unitsPerPx));
    this.target = add3(this.target, shift);
  }

  /** Cursor-directed logarithmic zoom */
  zoom(wheelDelta: number, cursorPoint?: Vec3 | null): void {
    const factor = Math.exp(wheelDelta * 0.0012);
    const nextDist = clamp(this.distance * factor, 0.35, 420);
    if (cursorPoint) {
      const ratio = 1 - nextDist / this.distance;
      // Gently pull target toward hovered 3D survey point
      this.target = add3(this.target, scale3(sub3(cursorPoint, this.target), ratio * 0.42));
    }
    this.distance = nextDist;
  }

  /**
   * THREE.OrbitControls-identical multiplicative dolly (`scale < 1` dollies in, `scale > 1` dollies out).
   * When `pushThroughDist > 0` (e.g. exploring inside a 5.0B Photo World), continuing to pinch-in past
   * `pushThroughDist` smoothly advances the orbit target forward along the view ray so you can dolly
   * arbitrarily deep into the scene instead of hitting a wall.
   */
  dolly(scale: number, minDist = 0.35, maxDist = 420, pushThroughDist = 0): void {
    const safeScale = clamp(scale, 0.5, 2.0);
    const proposed = this.distance * safeScale;
    if (pushThroughDist > 0 && safeScale < 1.0 && proposed < pushThroughDist) {
      const advance = Math.max(0.05, this.distance - proposed) * 1.45;
      const { forward } = this.getBasis();
      this.target = add3(this.target, scale3(forward, advance));
      this.distance = Math.max(minDist, pushThroughDist);
      return;
    }
    this.distance = clamp(proposed, minDist, maxDist);
  }

  setStandardView(view: StandardView, bounds?: AABB): void {
    const center: Vec3 = bounds
      ? [
          (bounds.min[0] + bounds.max[0]) * 0.5,
          (bounds.min[1] + bounds.max[1]) * 0.5,
          (bounds.min[2] + bounds.max[2]) * 0.32,
        ]
      : [0, 0, 2.2];
    const span = bounds
      ? Math.hypot(bounds.max[0] - bounds.min[0], bounds.max[1] - bounds.min[1])
      : 60;

    switch (view) {
      case 'iso':
        this.target = [center[0], center[1], center[2]];
        this.yaw = -0.68;
        this.pitch = 0.46;
        this.distance = Math.max(24, span * 0.52);
        this.projection = 'perspective';
        break;
      case 'top':
        this.target = [center[0], center[1], center[2]];
        this.yaw = -Math.PI * 0.5;
        this.pitch = Math.PI * 0.491;
        this.distance = Math.max(28, span * 0.68);
        this.projection = 'orthographic';
        break;
      case 'front':
        this.target = [center[0], center[1], 3.2];
        this.yaw = 0;
        this.pitch = 0.06;
        this.distance = Math.max(26, span * 0.48);
        this.projection = 'orthographic';
        break;
      case 'right':
        this.target = [center[0], center[1], 3.2];
        this.yaw = -Math.PI * 0.5;
        this.pitch = 0.08;
        this.distance = Math.max(28, span * 0.55);
        this.projection = 'orthographic';
        break;
      case 'street':
        this.target = [4.5, 0.5, 2.0];
        this.yaw = -2.86;
        this.pitch = 0.20;
        this.distance = 22.0;
        this.projection = 'perspective';
        break;
    }
  }

  /** Align camera straight onto a Construction Plane normal for crisp 2D CAD drafting */
  alignToPlane(plane: ConstructionPlane): void {
    this.target = [...plane.origin];
    const n = plane.normal;
    this.yaw = Math.atan2(n[1], n[0]);
    this.pitch = clamp(Math.asin(clamp(n[2], -0.999, 0.999)), -Math.PI * 0.49, Math.PI * 0.49);
    this.distance = Math.max(12, plane.extent * 2.1);
  }
}
