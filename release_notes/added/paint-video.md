gpui: On Linux, `Window::paint_video` draws NV12 video frames from a hardware decoder straight
from their DMABuf, without copying them through main memory. Decode on the GPU that
`Window::video_adapter` names, and check `Window::take_video_error` for frames that couldn't be
shown.
