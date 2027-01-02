use crate::{
    AnyElement, App, Bounds, Element, ElementId, GlobalElementId, InspectorElementId, IntoElement,
    LayoutId, Pixels, Point, Window, window::FrameRecordId, zoom::Zoom,
};

/// Draws `child` at `scale` times its size, with everything in it: text, images, borders, corners
/// and shadows. `1.0` changes nothing.
///
/// The child keeps the layout it would have without scaling, so nothing around it moves. Mouse
/// events reach what is drawn under the pointer, and elements within see positions as if nothing
/// was scaled. Two positions are not converted: where an input method shows its candidates, and
/// where a dragged element is drawn.
///
/// Views cached within the child are drawn from their cache while the scale changes only if an
/// element between them and `scaled` clips them, for example with `overflow_hidden`. A cached view
/// is painted anew when its content mask changes, and a mask from outside changes with the scale.
///
/// Meant for movement. Glyphs and icons are scaled as images of their full size, so text that
/// rests at another scale is softer than text of that size.
pub fn scaled(scale: f32, child: impl IntoElement) -> Scaled {
    Scaled {
        child: child.into_any_element(),
        scale,
        offset: Point::default(),
        origin: None,
    }
}

/// An element drawn at another scale. See [`scaled`].
pub struct Scaled {
    child: AnyElement,
    scale: f32,
    offset: Point<Pixels>,
    origin: Option<Box<dyn FnOnce(Bounds<Pixels>) -> Point<Pixels>>>,
}

impl Scaled {
    /// Sets the point that stays in place, from the bounds the child is laid out in. The center
    /// by default.
    pub fn origin(
        mut self,
        origin: impl FnOnce(Bounds<Pixels>) -> Point<Pixels> + 'static,
    ) -> Self {
        self.origin = Some(Box::new(origin));
        self
    }

    /// Moves the child by this much, in the units of its parent.
    pub fn offset(mut self, offset: Point<Pixels>) -> Self {
        self.offset = offset;
        self
    }
}

/// How a child is drawn that isn't drawn as it is.
#[doc(hidden)]
pub struct ScaledRecord {
    zoom: Zoom,
    record: FrameRecordId,
}

impl Element for Scaled {
    type RequestLayoutState = ();
    type PrepaintState = Option<ScaledRecord>;

    fn id(&self) -> Option<ElementId> {
        None
    }

    fn source_location(&self) -> Option<&'static core::panic::Location<'static>> {
        None
    }

    fn request_layout(
        &mut self,
        _id: Option<&GlobalElementId>,
        _inspector_id: Option<&InspectorElementId>,
        window: &mut Window,
        cx: &mut App,
    ) -> (LayoutId, ()) {
        (self.child.request_layout(window, cx), ())
    }

    fn prepaint(
        &mut self,
        _id: Option<&GlobalElementId>,
        _inspector_id: Option<&InspectorElementId>,
        bounds: Bounds<Pixels>,
        _request_layout: &mut (),
        window: &mut Window,
        cx: &mut App,
    ) -> Option<ScaledRecord> {
        let origin = match self.origin.take() {
            Some(origin) => origin(bounds),
            None => bounds.center(),
        };
        let zoom = Zoom::new(
            self.scale,
            origin.map(f32::from),
            self.offset.map(f32::from),
        );
        if zoom.is_identity() {
            self.child.prepaint(window, cx);
            return None;
        }
        let record = window.record_zoomed_prepaint(zoom, |window| {
            self.child.prepaint(window, cx);
        });
        Some(ScaledRecord { zoom, record })
    }

    fn paint(
        &mut self,
        _id: Option<&GlobalElementId>,
        _inspector_id: Option<&InspectorElementId>,
        _bounds: Bounds<Pixels>,
        _request_layout: &mut (),
        scaled: &mut Option<ScaledRecord>,
        window: &mut Window,
        cx: &mut App,
    ) {
        match scaled {
            Some(ScaledRecord { zoom, record }) => {
                window.record_zoomed_paint(*zoom, *record, |window| self.child.paint(window, cx));
            }
            None => self.child.paint(window, cx),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        Anchor, AppContext as _, BoxShadow, Context, Entity, InteractiveElement as _, Modifiers,
        MouseButton, ParentElement as _, PathBuilder, Render, ScaledPixels,
        StatefulInteractiveElement as _, StyleRefinement, Styled as _, TestAppContext,
        VisualTestContext, anchored, canvas, deferred, div, point, px, size,
    };
    use std::{
        cell::{Cell, RefCell},
        rc::Rc,
    };

    type Build = Rc<dyn Fn(&mut Window, &mut App) -> AnyElement>;

    struct Stage(Build);

    impl Render for Stage {
        fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
            (self.0)(window, cx)
        }
    }

    fn stage<E: IntoElement>(build: impl Fn(&mut Window, &mut App) -> E + 'static) -> Stage {
        Stage(Rc::new(move |window, cx| {
            build(window, cx).into_any_element()
        }))
    }

    fn show<E: IntoElement>(
        cx: &mut TestAppContext,
        build: impl Fn(&mut Window, &mut App) -> E + 'static,
    ) -> (Entity<Stage>, VisualTestContext) {
        let (stage, cx) = cx.add_window_view(|_, _| stage(build));
        cx.run_until_parked();
        (stage, cx)
    }

    fn device(x: f32, y: f32, width: f32, height: f32) -> Bounds<ScaledPixels> {
        // Test windows have two device pixels to each pixel.
        Bounds::new(point(px(x), px(y)), size(px(width), px(height))).scale(2.0)
    }

    #[track_caller]
    fn assert_bounds(found: Bounds<ScaledPixels>, expected: Bounds<ScaledPixels>) {
        let far = [
            found.origin.x.0 - expected.origin.x.0,
            found.origin.y.0 - expected.origin.y.0,
            found.size.width.0 - expected.size.width.0,
            found.size.height.0 - expected.size.height.0,
        ];
        assert!(
            far.iter().all(|far| far.abs() < 0.01),
            "{found:?} isn't {expected:?}"
        );
    }

    /// A box of 100 by 100 pixels at 40, 20.
    fn boxed() -> crate::Div {
        div().ml(px(40.)).mt(px(20.)).size(px(100.))
    }

    #[gpui::test]
    fn scales_everything_around_the_center(cx: &mut TestAppContext) {
        let (_, mut cx) = show(cx, |_, _| {
            let shadow = BoxShadow {
                color: crate::black(),
                offset: point(px(0.), px(10.)),
                blur_radius: px(8.),
                spread_radius: px(0.),
                inset: false,
            };
            div()
                .size_full()
                .child(scaled(
                    0.5,
                    boxed()
                        .rounded(px(12.))
                        .border_2()
                        .border_color(crate::red())
                        .bg(crate::blue())
                        .shadow(vec![shadow]),
                ))
                .child(div().size(px(10.)).bg(crate::green()))
        });
        cx.update(|window, _| {
            let scene = &window.rendered_frame.scene;
            let quad = scene
                .quads
                .iter()
                .find(|quad| quad.corner_radii.top_left > ScaledPixels(0.))
                .unwrap();
            assert_bounds(quad.bounds, device(65., 45., 50., 50.));
            assert_eq!(quad.corner_radii.top_left, ScaledPixels(12.));
            let border = scene
                .quads
                .iter()
                .find(|quad| quad.border_color == crate::red())
                .unwrap();
            assert_eq!(border.border_widths.left, ScaledPixels(2.));
            let shadow = &scene.shadows[0];
            assert_eq!(shadow.blur_radius, ScaledPixels(8.));
            assert_bounds(shadow.shape_bounds, device(65., 50., 50., 50.));
            let below = scene
                .quads
                .iter()
                .find(|quad| quad.background == crate::green().into())
                .unwrap();
            assert_bounds(below.bounds, device(0., 120., 10., 10.));
        });
    }

    #[gpui::test]
    fn the_origin_stays_and_the_offset_is_not_scaled(cx: &mut TestAppContext) {
        let (_, mut cx) = show(cx, |_, _| {
            scaled(0.5, boxed().bg(crate::blue()))
                .origin(|bounds| bounds.bottom_right())
                .offset(point(px(10.), px(0.)))
        });
        cx.update(|window, _| {
            let quad = window.rendered_frame.scene.quads[0];
            assert_bounds(quad.bounds, device(100., 70., 50., 50.));
        });
    }

    #[gpui::test]
    fn scales_paths_and_masks(cx: &mut TestAppContext) {
        let scale = Rc::new(Cell::new(1.0));
        let shown = scale.clone();
        let (stage, mut cx) = show(cx, move |_, _| {
            scaled(
                shown.get(),
                div().size(px(100.)).overflow_hidden().child(
                    canvas(
                        |_, _, _| {},
                        |_, _, window, _| {
                            let mut path = PathBuilder::fill();
                            path.move_to(point(px(20.), px(40.)));
                            path.line_to(point(px(60.), px(40.)));
                            path.line_to(point(px(60.), px(80.)));
                            path.close();
                            window.paint_path(path.build().unwrap(), crate::red());
                        },
                    )
                    .size_full(),
                ),
            )
            .origin(|bounds| bounds.origin)
        });
        let read = |cx: &mut VisualTestContext| {
            cx.update(|window, _| {
                let scene = &window.rendered_frame.scene;
                let path = crate::scene::Primitive::from(scene.paths[0].clone());
                (path.content_mask().bounds, *path.bounds())
            })
        };
        let (mask, path) = read(&mut cx);
        assert_bounds(mask, device(0., 0., 100., 100.));
        scale.set(0.5);
        stage.update(&mut cx, |_, cx| cx.notify());
        cx.run_frame();
        let (small_mask, small_path) = read(&mut cx);
        assert_bounds(small_mask, device(0., 0., 50., 50.));
        // Its edge is smoothed over the same width at every size.
        let center = |bounds: Bounds<ScaledPixels>| bounds.center().map(|at| at.0);
        assert_eq!(center(small_path), center(path).map(|at| at * 0.5));
        assert!(small_path.size.width.0 < path.size.width.0 * 0.6);
    }

    #[gpui::test]
    fn the_mouse_reaches_what_is_drawn_under_it(cx: &mut TestAppContext) {
        let clicks = Rc::new(RefCell::new(Vec::new()));
        let log = clicks.clone();
        let (_, mut cx) = show(cx, move |_, _| {
            let log = log.clone();
            scaled(
                0.5,
                // Nested, and both around their centers: 100 pixels look like 25.
                scaled(
                    0.5,
                    boxed().on_mouse_down(MouseButton::Left, move |event, window, _| {
                        log.borrow_mut()
                            .push((event.position, window.mouse_position()));
                    }),
                ),
            )
        });
        // Within the box as it is laid out, and within it as it is drawn.
        for at in [point(px(50.), px(30.)), point(px(80.), px(70.))] {
            cx.simulate_mouse_down(at, MouseButton::Left, Modifiers::none());
            cx.simulate_mouse_up(at, MouseButton::Left, Modifiers::none());
        }
        let within = point(px(50.), px(70.));
        assert_eq!(clicks.take(), [(within, within)]);
        assert_eq!(
            cx.update(|window, _| window.mouse_position()),
            point(px(80.), px(70.))
        );
    }

    #[gpui::test]
    fn what_is_drawn_under_the_mouse_is_hovered(cx: &mut TestAppContext) {
        let (_, mut cx) = show(cx, |_, _| {
            let mark = div()
                .size(px(10.))
                .bg(crate::red())
                .group_hover("box", |style| style.bg(crate::blue()));
            scaled(0.5, boxed().group("box").child(mark)).origin(|bounds| bounds.origin)
        });
        // The box is laid out up to 140, 120 and drawn up to 90, 70.
        for (at, color) in [
            (point(px(80.), px(60.)), crate::blue()),
            (point(px(120.), px(100.)), crate::red()),
        ] {
            cx.simulate_mouse_move(at, None, Modifiers::none());
            cx.run_frame();
            cx.update(|window, _| {
                assert_eq!(
                    window.rendered_frame.scene.quads[0].background,
                    color.into()
                );
            });
        }
    }

    #[gpui::test]
    fn layers_are_scaled_and_drawing_sees_the_mouse_within(cx: &mut TestAppContext) {
        let seen = Rc::new(Cell::new(Point::default()));
        let mouse = seen.clone();
        let (stage, mut cx) = show(cx, move |_, _| {
            let mouse = mouse.clone();
            let layer = canvas(
                |_, _, _| {},
                move |bounds, _, window, _| {
                    mouse.set(window.mouse_position());
                    window
                        .paint_layer(|window| window.paint_quad(crate::fill(bounds, crate::red())));
                },
            );
            scaled(0.5, layer.size(px(100.))).origin(|bounds| bounds.origin)
        });
        cx.simulate_mouse_move(point(px(30.), px(40.)), None, Modifiers::none());
        stage.update(&mut cx, |_, cx| cx.notify());
        cx.run_frame();
        assert_eq!(seen.get(), point(px(60.), px(80.)));
        cx.update(|window, _| {
            let quad = window.rendered_frame.scene.quads[0];
            assert_bounds(quad.bounds, device(0., 0., 50., 50.));
        });
    }

    #[gpui::test]
    fn what_is_deferred_within_is_scaled_too(cx: &mut TestAppContext) {
        let clicks = Rc::new(Cell::new(0));
        let count = clicks.clone();
        let (_, mut cx) = show(cx, move |_, _| {
            let count = count.clone();
            let list = div()
                .size(px(40.))
                .bg(crate::red())
                .on_mouse_down(MouseButton::Left, move |_, _, _| count.set(count.get() + 1));
            scaled(
                0.5,
                div().size(px(100.)).child(deferred(
                    anchored()
                        .anchor(Anchor::TopLeft)
                        .position(point(px(20.), px(20.)))
                        .child(list),
                )),
            )
            .origin(|bounds| bounds.origin)
        });
        cx.update(|window, _| {
            let quad = window.rendered_frame.scene.quads[0];
            assert_bounds(quad.bounds, device(10., 10., 20., 20.));
            assert_eq!(window.zoom, Zoom::IDENTITY);
        });
        for at in [px(15.), px(40.)] {
            cx.simulate_mouse_down(point(at, at), MouseButton::Left, Modifiers::none());
        }
        assert_eq!(clicks.get(), 1);
    }

    struct Counted {
        renders: Rc<Cell<usize>>,
        defers: bool,
    }

    impl Render for Counted {
        fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
            self.renders.set(self.renders.get() + 1);
            let quad = div().size(px(40.)).bg(crate::red());
            if self.defers {
                deferred(quad).into_any_element()
            } else {
                quad.into_any_element()
            }
        }
    }

    #[gpui::test]
    fn a_cached_view_is_drawn_from_its_cache_at_every_scale(cx: &mut TestAppContext) {
        for (defers, rendered) in [(false, 1), (true, 2)] {
            let renders = Rc::new(Cell::new(0));
            let scale = Rc::new(Cell::new(0.5));
            let (view, shown) = (
                cx.new(|_| Counted {
                    renders: renders.clone(),
                    defers,
                }),
                scale.clone(),
            );
            let (stage, mut cx) = show(cx, move |_, _| {
                let style = StyleRefinement::default().size(px(40.));
                let view = crate::AnyView::from(view.clone()).cached(style);
                let cut = div().size(px(40.)).overflow_hidden().child(view);
                scaled(shown.get(), cut).origin(|bounds| bounds.origin)
            });
            scale.set(0.25);
            stage.update(&mut cx, |_, cx| cx.notify());
            cx.run_frame();
            cx.update(|window, _| {
                let quad = window.rendered_frame.scene.quads[0];
                assert_bounds(quad.bounds, device(0., 0., 10., 10.));
            });
            assert_eq!(renders.get(), rendered, "deferred: {defers}");
        }
    }

    #[gpui::test]
    fn assistive_technology_gets_places_in_the_window(cx: &mut TestAppContext) {
        let (stage, mut cx) = show(cx, |_, _| {
            let button = div().id("button").role(accesskit::Role::Button);
            scaled(0.5, button.size(px(100.))).origin(|bounds| bounds.origin)
        });
        cx.simulate_accessibility_activation();
        stage.update(&mut cx, |_, cx| cx.notify());
        cx.run_frame();
        cx.update(|window, _| {
            let tree = window.last_a11y_tree_update().unwrap();
            let (_, button) = tree
                .nodes
                .iter()
                .find(|(_, node)| node.role() == accesskit::Role::Button)
                .unwrap();
            let bounds = button.bounds().unwrap();
            assert_eq!((bounds.x1, bounds.y1), (100.0, 100.0));
        });
    }
}
