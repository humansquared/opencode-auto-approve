# opencode-auto-approve

OpenCode V2 plugin that gates auto-approved tool calls through an LLM permission classifier. Safe, non-destructive calls proceed silently; destructive or risky calls come back as tool errors the agent self-corrects from. This fork uses a safety-only policy: the judge decides whether an action is safe, not whether the user explicitly asked for it.

## AI-assisted commits

Almost every change here is made with an AI agent, so every commit must credit both the human and the agent:

- One of author / co-author is the human who prompted the agent. The other is the agent. It doesn't matter which is which (e.g. human as author + agent as `Co-authored-by`, or agent as author + human as `Co-authored-by`), but both must be there, so we always know who ordered the change.
- Never commit with only the agent and no human, or only the human when an agent wrote the change.
- At the end of the commit message, add the actual AI model used and the session link or id when available:

    Co-authored-by: <Agent / model name> <agent email>
    AI-Model: <exact model, e.g. the one shown in your session>
    AI-Session: <session URL or id>

- Use the human's GitHub noreply address if you don't know their email. Never rewrite existing history to change attribution.
