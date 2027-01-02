//! A drop shadow is cut out below its own box, as in CSS, without a seam along the box's edge.

use anyhow::Result;
use gpui::{
    Bounds, BoxShadow, Corners, Hsla, Pixels, black, canvas, div, prelude::*, px, red, scaled,
    size, transparent_black, white,
};
use gpui_visual_tests::{Backdrop, ScaleFactor, SceneRenderer, SceneSpec, Variant};
use image::{Rgba, RgbaImage};

const RED: Rgba<u8> = Rgba([255, 0, 0, 255]);
const WHITE: Rgba<u8> = Rgba([255, 255, 255, 255]);

/// How far the shadow in [`Cut::Within`] starts inside its box.
const WITHIN: Pixels = px(8.);

#[derive(Clone, Copy)]
enum Cut {
    /// The shadow of the box itself.
    AtTheBox,
    /// The same shadow, cast by a smaller box, so that it reaches under the edge of the box.
    Within,
}

/// A box over its shadow, drawn with [`scaled`] at `zoom`, off the pixel grid.
fn render(
    renderer: &mut SceneRenderer,
    scale: f32,
    zoom: f32,
    radii: Corners<Pixels>,
    fill: Hsla,
    cut: Cut,
) -> Result<RgbaImage> {
    struct Root<F>(F);
    impl<E: IntoElement, F: Fn() -> E + 'static> Render for Root<F> {
        fn render(
            &mut self,
            _: &mut gpui::Window,
            _: &mut gpui::Context<Self>,
        ) -> impl IntoElement {
            (self.0)()
        }
    }

    let paint = move |bounds: Bounds<Pixels>, window: &mut gpui::Window| {
        let shadow = BoxShadow::new(px(0.), px(0.), black()).blur_radius(px(6.));
        let (caster, caster_radii, shadow) = match cut {
            Cut::AtTheBox => (bounds, radii, shadow),
            Cut::Within => (
                bounds.dilate(-WITHIN),
                radii.map(|radius| *radius - WITHIN),
                shadow.spread_radius(WITHIN),
            ),
        };
        window.paint_drop_shadows(caster, caster_radii, &[shadow]);
        window.paint_quad(gpui::quad(
            bounds,
            radii,
            fill,
            px(0.),
            transparent_black(),
            Default::default(),
        ));
    };
    let scene = SceneSpec::new(
        "shadow_cut",
        "",
        size(px(120.), px(100.)),
        move |_, _, cx| {
            let content = move || {
                div().size_full().bg(white()).pl(px(24.)).pt(px(22.)).child(
                    scaled(
                        zoom,
                        canvas(
                            |_, _, _| (),
                            move |bounds, _, window, _| paint(bounds, window),
                        )
                        .w(px(64.))
                        .h(px(48.)),
                    )
                    .into_any_element(),
                )
            };
            cx.new(|_| Root(content)).into()
        },
    );
    let variant = Variant {
        scale: ScaleFactor(scale),
        backdrop: Backdrop::Light,
    };
    Ok(renderer.render(&scene, variant)?.remove(0).image)
}

fn corners() -> [Corners<Pixels>; 3] {
    let mixed = Corners {
        top_left: px(16.),
        top_right: px(20.),
        bottom_right: px(24.),
        bottom_left: px(17.3),
    };
    [Corners::all(px(16.)), Corners::all(px(24.)), mixed]
}

const SCALES: [f32; 4] = [1., 1.25, 1.5, 2.];
const ZOOMS: [f32; 5] = [1., 0.97, 0.953, 0.9, 1.07];

#[test]
fn no_shadow_lies_below_a_box_that_lets_it_through() -> Result<()> {
    let mut renderer = SceneRenderer::new()?;
    for scale in SCALES {
        for zoom in ZOOMS {
            for radii in corners().into_iter().chain([Corners::default()]) {
                let name = format!("scale {scale}, zoom {zoom}, {radii:?}");
                let mut draw =
                    |fill| render(&mut renderer, scale, zoom, radii, fill, Cut::AtTheBox);
                let solid = draw(red())?;
                let clear = draw(transparent_black())?;
                let covers = |x: u32, y: u32| *solid.get_pixel(x, y) == RED;
                // On the pixel grid every pixel of a rectangle counts. Else the shadow may reach
                // one pixel under the edge, which the box may cover only in part.
                let reach = u32::from(zoom != 1. || radii != Corners::default());
                let mut below = 0;
                for (x, y, pixel) in clear.enumerate_pixels() {
                    let mut around = (x.saturating_sub(reach)..=x + reach)
                        .flat_map(|x| (y.saturating_sub(reach)..=y + reach).map(move |y| (x, y)));
                    if covers(x, y) && around.all(|(x, y)| covers(x, y)) {
                        below += 1;
                        assert_eq!(*pixel, WHITE, "{name}: at {x}, {y}");
                    }
                }
                assert!(below > 1500, "{name}: {below}");
                assert!(clear.pixels().any(|it| it.0[0] < 160), "{name}: no shadow");
            }
        }
    }
    Ok(())
}

#[test]
fn an_opaque_box_has_no_seam_to_its_shadow() -> Result<()> {
    let mut renderer = SceneRenderer::new()?;
    for scale in SCALES {
        for zoom in ZOOMS {
            for radii in corners() {
                let mut draw = |cut| render(&mut renderer, scale, zoom, radii, red(), cut);
                let (cut, whole) = (draw(Cut::AtTheBox)?, draw(Cut::Within)?);
                let apart = cut.pixels().zip(whole.pixels());
                let apart = apart.map(|(a, b)| {
                    let channels = a.0.iter().zip(b.0);
                    channels.map(|(a, b)| a.abs_diff(b)).max().unwrap_or(0)
                });
                let apart = apart.max().unwrap_or(0);
                assert!(
                    apart <= 1,
                    "scale {scale}, zoom {zoom}, {radii:?}: {apart} levels"
                );
            }
        }
    }
    Ok(())
}
