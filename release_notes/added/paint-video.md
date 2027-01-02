gpui: On Linux and Windows, `Window::paint_video` draws NV12 video frames from a hardware decoder
straight from GPU memory, without copying them through main memory. Linux takes DMABufs, Windows
shared Direct3D 11 textures with a keyed mutex. Decode on the GPU that `Window::video_adapter`
names, and check `Window::take_video_error` for frames that couldn't be shown.
The picture can have round corners, and fades and scales with the elements around it.
