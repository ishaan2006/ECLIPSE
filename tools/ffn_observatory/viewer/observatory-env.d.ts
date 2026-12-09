// The viewer loads three.js from a pinned CDN URL at runtime. This ambient declaration types that module as `any`
// so the check covers the viewer's own code. Three.js itself is not type-checked.
declare module "https://cdn.jsdelivr.net/npm/three@0.170.0/build/three.module.js";
