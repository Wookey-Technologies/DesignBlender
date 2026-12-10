We have Codex cli and Antigravity cli sub agents for collaborative planning runs, planning validation, code implementation, and code review. 
In general:
Prefer agy agents for implementation.
Use codex agents for review and implementation
Use Fable for creation of visual work like UI and graphics.
Keep yourself high level for, project management, and decision making to the extent possible.

Codex and Antigravity agents often take a long time, so be sure to run them in the background instead of polling.

codex exec --sandbox danger-full-access "your prompt" < /dev/null > .codex-reviews/reviewName-n.log
