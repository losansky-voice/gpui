gpui: Drop shadows are now cut out below the element that casts them, as in CSS.
A shadow no longer darkens a translucent background or shows through an element
that fades. Code that builds `Shadow` itself has to set `element_bounds` and
`corner_radii` to the box that casts the shadow.
