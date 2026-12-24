# Regenerate from the repository root with VHS (https://github.com/charmbracelet/vhs):
#   vhs docs/demo/quickstart.tape
# It needs the tool installed (pip install overfit-audit) and writes docs/demo/quickstart.gif.
Output docs/demo/quickstart.gif

Set Shell "bash"
Set FontSize 15
Set Width 1280
Set Height 640
Set Padding 20
Set Framerate 12
Set TypingSpeed 35ms
Set Theme "Builtin Dark"

Hide
Type "export PS1='$ ' && clear"
Enter
Show

Hide
Type "cd $(mktemp -d) && clear"
Enter
Show
Type "# 40 made-up trading rules, none with any skill"
Enter
Type "overfit-audit example trials.csv"
Enter
Sleep 2s
Type "clear"
Enter
Type "overfit-audit audit trials.csv | head -n 15"
Enter
Sleep 8s
