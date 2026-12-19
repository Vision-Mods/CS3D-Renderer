//! CS3D Renderer on wgpu: draws the world of Chris Sawyer-era sprite games in 3D, as a renderer plugin the game loads
//! at run time. It serves OpenLoco's plugin API (`vendor/openloco/RendererPluginApi.h`, `openloco`) and OpenRCT2's
//! (`vendor/openrct2/RendererPluginApi.h`, `openrct2`), over what they share (`host`).

mod atlas;
mod camera;
mod demo;
mod geometry;
pub mod gpu;
pub mod headset;
mod host;
mod openloco;
mod openrct2;
mod options;
mod parallel;
mod reference;
mod renderers;
mod terrain;

const PLUGIN_ID: &std::ffi::CStr = c"cs3d.renderer";
const PLUGIN_NAME: &std::ffi::CStr = c"CS3D Renderer";

pub use atlas::ATLAS_SIZE;
pub use geometry::Card;
pub use openloco::openloco_renderer_plugin;
pub use openrct2::openrct2_renderer_plugin;
pub use reference::{Scene, Target};
