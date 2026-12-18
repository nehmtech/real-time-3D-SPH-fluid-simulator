import { type Vec3, add, cross, lookAt, multiply, normalize, perspective, scale, sub } from "./math/mat4.ts";

/** Orbit camera: yaw/pitch/distance around a target. */
export class OrbitCamera {
  yaw = 0.6;
  pitch = 0.35;
  distance = 2.0;
  target: Vec3 = [0.5, 0.3, 0.25];
  readonly fovY = Math.PI / 4;
  near = 0.05;
  far = 50;

  rotate(dxPixels: number, dyPixels: number): void {
    this.yaw -= dxPixels * 0.005;
    this.pitch = Math.max(-1.5, Math.min(1.5, this.pitch + dyPixels * 0.005));
  }

  zoom(wheelDelta: number): void {
    this.distance = Math.max(0.3, Math.min(20, this.distance * Math.exp(wheelDelta * 0.001)));
  }

  eye(): Vec3 {
    const cp = Math.cos(this.pitch);
    return add(this.target, scale([cp * Math.sin(this.yaw), Math.sin(this.pitch), cp * Math.cos(this.yaw)], this.distance));
  }

  view(): Float32Array { return lookAt(this.eye(), this.target, [0, 1, 0]); }
  proj(aspect: number): Float32Array { return perspective(this.fovY, aspect, this.near, this.far); }
  viewProj(aspect: number): Float32Array { return multiply(this.proj(aspect), this.view()); }

  /** World-space ray through a pixel given in NDC (x right, y up, both -1..1). */
  ray(ndcX: number, ndcY: number, aspect: number): { origin: Vec3; dir: Vec3 } {
    const eye = this.eye();
    const f = normalize(sub(this.target, eye));
    const right = normalize(cross(f, [0, 1, 0]));
    const up = cross(right, f);
    const t = Math.tan(this.fovY / 2);
    const dir = normalize(add(add(f, scale(right, ndcX * t * aspect)), scale(up, ndcY * t)));
    return { origin: eye, dir };
  }
}
