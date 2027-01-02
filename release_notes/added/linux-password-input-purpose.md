gpui_platform_linux: Tell input methods that a text region holds a password.
Return `TextInputPurpose::Password` from `text_input_configuration` and the
Wayland text input gets the matching content type, while X11 keeps such keys
away from the XIM server. Dead keys and compose sequences keep working.
