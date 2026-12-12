Output assets/demos/chat.gif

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
Type "rm -f ${LLAMA_MCP_HOME:-/mnt/ai}/sessions/demo.json"
Enter
Type "clear"
Enter
Wait+Line /➜/
Show

Hide
Type "source .venv/bin/activate"
Enter
Sleep 500ms
Show
Type "llama-mcp-chat --session demo --preset digest"
Enter
Wait+Line@20s /^\[demo \|.*\]>/
Sleep 400ms

Type "/inspect on"
Enter
Wait+Line@10s /^\[demo \|.*\]>/
Sleep 400ms

Type "/autocompact 4k"
Enter
Wait+Line@10s /^\[demo \|.*\]>/
Sleep 400ms

Type "How does output sanitisation in llama-mcp-bridge strip reasoning tags (under 3 lines)?"
Enter
Sleep 300ms
Hide
Wait+Line@90s /^\[demo \|.*\]>/
Show
Sleep 800ms

Type "/preset coder"
Enter
Wait+Line@10s /^\[demo \|.*\]>/
Sleep 300ms

Type "Show a 3-line Python snippet using output sanitisation in llama-mcp-bridge."
Enter
Sleep 300ms
Hide
Wait+Line@120s /^\[demo \|.*\]>/
Show
Sleep 3.5s

Type "/quit"
Enter
Wait+Line@10s /➜/
Sleep 300ms