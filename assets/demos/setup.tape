Output assets/demos/setup.gif

Set Shell "zsh"
Set FontSize 16
Set Width 1000
Set Height 760
Set TypingSpeed 22ms
Set CursorBlink false
Set Theme "Catppuccin Mocha"

Hide
Type "export LANG=C.UTF-8 LC_ALL=C.UTF-8 PROMPT='%F{green}➜%f %F{cyan}%1~%f '"
Enter
Type "clear"
Enter
Wait+Line /➜/
Show

Type "uv tool install llama-mcp-bridge@latest"
Enter
Wait+Line@60s /➜/
Sleep 1.5s

Type "clear"
Enter
Wait+Line /➜/

Hide
Type "source .venv/bin/activate"
Enter
Sleep 500ms
Show
Type "llama-mcp-models list"
Enter
Wait+Line@15s /➜/
Sleep 3.5s