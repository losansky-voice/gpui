gpui: Add `scaled`, which draws an element at another scale, with its text,
images, borders and shadows, without laying it out again. Mouse events reach
what is drawn under the pointer. Use it to let dialogs and menus grow.
