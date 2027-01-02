use crate::{
    BackGestureEvent, Background, Bounds, ContentMask, Corners, Edges, FileDropEvent,
    LongPressEvent, MouseDownEvent, MouseExitEvent, MouseMoveEvent, MousePressureEvent,
    MouseUpEvent, PinchEvent, Point, Quad, ScaledPixels, ScrollEvent, Shadow, TouchDragEvent,
    TransformationMatrix, Underline, point, size,
};
use std::{
    any::Any,
    fmt::Debug,
    ops::{Add, Mul},
};

/// A length that a [`Zoom`] can change.
pub(crate) trait Length:
    Copy + Debug + Default + PartialEq + Add<Output = Self> + Mul<f32, Output = Self> + From<f32>
{
}

impl<T> Length for T where
    T: Copy + Debug + Default + PartialEq + Add<Output = T> + Mul<f32, Output = T> + From<f32>
{
}

/// Scales what lies within an element and then moves it, without changing its layout.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Zoom {
    scale: f32,
    offset: Point<f32>,
}

impl Zoom {
    pub(crate) const IDENTITY: Self = Self {
        scale: 1.0,
        offset: Point { x: 0.0, y: 0.0 },
    };

    /// Nothing can be seen or hit at a smaller scale, and it still has an inverse.
    const MIN_SCALE: f32 = 1e-4;

    /// Scales around `origin`, which ends up at `origin + offset`.
    pub(crate) fn new(scale: f32, origin: Point<f32>, offset: Point<f32>) -> Self {
        let scale = if scale.is_finite() {
            scale.max(Self::MIN_SCALE)
        } else {
            1.0
        };
        Self {
            scale,
            offset: point(
                origin.x * (1.0 - scale) + offset.x,
                origin.y * (1.0 - scale) + offset.y,
            ),
        }
    }

    pub(crate) fn is_identity(&self) -> bool {
        *self == Self::IDENTITY
    }

    /// This zoom within `outer`.
    pub(crate) fn within(&self, outer: &Self) -> Self {
        Self {
            scale: self.scale * outer.scale,
            offset: point(
                self.offset.x * outer.scale + outer.offset.x,
                self.offset.y * outer.scale + outer.offset.y,
            ),
        }
    }

    /// The same zoom for lengths that are `factor` times as large.
    pub(crate) fn in_units_of(&self, factor: f32) -> Self {
        Self {
            scale: self.scale,
            offset: self.offset.map(|offset| offset * factor),
        }
    }

    pub(crate) fn inverse(&self) -> Self {
        let scale = self.scale.recip();
        Self {
            scale,
            offset: self.offset.map(|offset| -offset * scale),
        }
    }

    pub(crate) fn length<T: Length>(&self, length: T) -> T {
        length * self.scale
    }

    pub(crate) fn point<T: Length>(&self, at: Point<T>) -> Point<T> {
        point(
            at.x * self.scale + T::from(self.offset.x),
            at.y * self.scale + T::from(self.offset.y),
        )
    }

    pub(crate) fn bounds<T: Length>(&self, bounds: Bounds<T>) -> Bounds<T> {
        Bounds {
            origin: self.point(bounds.origin),
            size: size(
                self.length(bounds.size.width),
                self.length(bounds.size.height),
            ),
        }
    }

    pub(crate) fn mask<T: Length>(&self, mask: ContentMask<T>) -> ContentMask<T> {
        let ContentMask { bounds } = mask;
        ContentMask {
            bounds: self.bounds(bounds),
        }
    }

    pub(crate) fn corners<T: Length>(&self, corners: Corners<T>) -> Corners<T> {
        let Corners {
            top_left,
            top_right,
            bottom_right,
            bottom_left,
        } = corners;
        Corners {
            top_left: self.length(top_left),
            top_right: self.length(top_right),
            bottom_right: self.length(bottom_right),
            bottom_left: self.length(bottom_left),
        }
    }

    fn edges<T: Length>(&self, edges: Edges<T>) -> Edges<T> {
        let Edges {
            top,
            right,
            bottom,
            left,
        } = edges;
        Edges {
            top: self.length(top),
            right: self.length(right),
            bottom: self.length(bottom),
            left: self.length(left),
        }
    }

    /// The pattern of a background has lengths of its own. Gradients follow the bounds.
    pub(crate) fn background(&self, background: Background) -> Background {
        background.scale_pattern(self.scale)
    }

    /// Applies after the transformation a sprite already has.
    pub(crate) fn after(&self, transformation: TransformationMatrix) -> TransformationMatrix {
        TransformationMatrix {
            rotation_scale: [[self.scale, 0.0], [0.0, self.scale]],
            translation: [self.offset.x, self.offset.y],
        }
        .compose(transformation)
    }

    pub(crate) fn quad(&self, quad: Quad) -> Quad {
        let Quad {
            order,
            border_style,
            bounds,
            content_mask,
            background,
            border_color,
            corner_radii,
            border_widths,
        } = quad;
        Quad {
            order,
            border_style,
            bounds: self.bounds(bounds),
            content_mask: self.mask(content_mask),
            background: self.background(background),
            border_color,
            corner_radii: self.corners(corner_radii),
            border_widths: self.edges(border_widths),
        }
    }

    pub(crate) fn shadow(&self, shadow: Shadow) -> Shadow {
        let Shadow {
            order,
            blur_radius,
            bounds,
            element_bounds,
            corner_radii,
            content_mask,
            color,
            shape_bounds,
            shape_corner_radii,
            inset,
            pad,
        } = shadow;
        Shadow {
            order,
            blur_radius: self.length(blur_radius),
            bounds: self.bounds(bounds),
            element_bounds: self.bounds(element_bounds),
            corner_radii: self.corners(corner_radii),
            content_mask: self.mask(content_mask),
            color,
            shape_bounds: self.bounds(shape_bounds),
            shape_corner_radii: self.corners(shape_corner_radii),
            inset,
            pad,
        }
    }

    pub(crate) fn underline(&self, underline: Underline) -> Underline {
        let Underline {
            order,
            wave_thickness,
            bounds,
            content_mask,
            color,
            thickness,
            wavy,
        } = underline;
        Underline {
            order,
            wave_thickness: self.length::<ScaledPixels>(wave_thickness),
            bounds: self.bounds(bounds),
            content_mask: self.mask(content_mask),
            color,
            thickness: self.length(thickness),
            wavy,
        }
    }

    /// The mouse event as an element within this zoom gets it. `None` for an event without a
    /// position.
    pub(crate) fn event_within(&self, event: &dyn Any) -> Option<Box<dyn Any>> {
        let outside = self.inverse();
        macro_rules! with_position {
            ($($event:ty { $($position:ident),+ }),+ $(,)?) => {$(
                if let Some(event) = event.downcast_ref::<$event>() {
                    let mut event = event.clone();
                    $(event.$position = outside.point(event.$position);)+
                    return Some(Box::new(event));
                }
            )+};
        }
        with_position!(
            MouseDownEvent { position },
            MouseUpEvent { position },
            MouseMoveEvent { position },
            MousePressureEvent { position },
            MouseExitEvent { position },
            ScrollEvent { position },
            PinchEvent { position },
            LongPressEvent {
                start_position,
                position
            },
            TouchDragEvent {
                start_position,
                position
            },
            BackGestureEvent { start_position },
        );
        match event.downcast_ref::<FileDropEvent>()? {
            FileDropEvent::Entered { position, paths } => Some(Box::new(FileDropEvent::Entered {
                position: outside.point(*position),
                paths: paths.clone(),
            })),
            FileDropEvent::Pending { position } => Some(Box::new(FileDropEvent::Pending {
                position: outside.point(*position),
            })),
            FileDropEvent::Submit { position } => Some(Box::new(FileDropEvent::Submit {
                position: outside.point(*position),
            })),
            FileDropEvent::Exited | FileDropEvent::Ended => None,
        }
    }
}
