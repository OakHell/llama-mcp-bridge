Output assets/demos/mcp.gif

Set Shell "zsh"
Set FontSize 16
Set Width 1000
Set Height 740
Set TypingSpeed 22ms
Set CursorBlink false
Set Theme "Catppuccin Mocha"

Hide
Type "export LANG=C.UTF-8 LC_ALL=C.UTF-8 PROMPT='%F{green}➜%f %F{cyan}%1~%f '"
Enter
Type "source .venv/bin/activate"
Enter
Type "clear"
Enter
Wait+Line /➜/
Show

Type "uv run python scripts/demo_mcp_client.py get_bridge_status"
Enter
Wait+Line@30s /➜/
Sleep 2s