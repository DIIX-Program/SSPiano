# SSPiano Studio — Volaro Reference Analysis

## 1. Inspection Status

- **Live Demo URL**: `https://demo.codeandchill.store/volaro/`
- **Product Page**: `https://codeandchill.store/templates/volaro`
- **Browser Inspection Status**: **BLOCKED / PENDING** — The `browser` subagent (`chrome_devtools` MCP `list_pages`) timed out after 60s waiting for Chrome remote debugging approval (`"Allow remote debugging?"` dialog / `chrome://inspect/#remote-debugging`). Per evidence-first rules, no unverified live screenshots or computed CSS values are fabricated.
- **Installed Skill**: Reviewed global `clone-website` skill (`SKILL.md`: Map -> Observe -> Build -> Compare).

## 2. Reference Patterns Adapted for SSPiano

From the Volaro product specification and design brief:
- **Visual Direction**: Monochrome black/white/charcoal foundations, neutral grey surfaces, thin `1px` borders, restrained shadows, refined rounded corners, and a single controlled warm orange accent (`#ea580c` / `#f97316`).
- **Application Shell**: Collapsible left sidebar (expanded + compact icon-rail), clean top header with breadcrumbs & contextual actions, `Cmd/Ctrl + K` command palette, light/dark theme toggle, and responsive mobile drawer/navigation.
- **Information Architecture**: Metric summary tiles, structured filterable/sortable tables, activity timelines, and clean empty/loading/error states.
- **Excluded Domain Logic**: All travel/flight/booking/seat-map/boarding-pass concepts are excluded; patterns are adapted purely to Computer Vision dataset inspection, annotation review, inference jobs, and ORB/metric diagnostics.
