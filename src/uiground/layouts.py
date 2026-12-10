"""Synthetic web-UI layout families.

Each *family* is a distinct app layout (page skeleton + region arrangement + content domain). A family function
takes a seeded RNG and a theme and returns an HTML body. Every interactive element carries
``data-t`` (element type) and ``data-d`` (the human description used to build instructions), so the renderer can
read bounding boxes straight from the DOM.

The train / held-out split is by *family*: held-out families never appear in training, so the eval measures
grounding on unseen layouts, not memorised positions.
"""
from __future__ import annotations

import html
import random
from dataclasses import dataclass

# --------------------------------------------------------------------------------------------- theme

FONTS = [
    "Helvetica, Arial, sans-serif", "Georgia, serif", "Verdana, sans-serif", "'Trebuchet MS', sans-serif",
    "'Courier New', monospace", "Avenir, sans-serif", "'Gill Sans', sans-serif", "Menlo, monospace",
]

ICONS = {
    "settings": "⚙", "search": "🔍", "notifications": "🔔", "mail": "✉", "favorite": "★", "edit": "✎",
    "delete": "🗑", "download": "⬇", "refresh": "⟳", "menu": "☰", "close": "✕", "add": "＋", "share": "↗",
    "more options": "⋮", "like": "♥", "profile": "👤", "info": "ⓘ", "print": "🖨", "upload": "⬆", "help": "?",
    "home": "⌂", "lock": "🔒", "calendar": "📅", "attach": "📎", "camera": "📷", "play": "▶", "pause": "⏸",
    "next": "⏭", "previous": "⏮", "shuffle": "🔀", "repeat": "🔁", "volume": "🔊", "filter": "⏷",
}


@dataclass
class Theme:
    font: str
    size: int
    hue: int
    dark: bool
    radius: int
    pad: int

    @classmethod
    def sample(cls, rng: random.Random) -> "Theme":
        return cls(font=rng.choice(FONTS), size=rng.randint(12, 17), hue=rng.randint(0, 359),
                   dark=rng.random() < 0.3, radius=rng.choice([0, 3, 6, 10, 16]), pad=rng.randint(4, 12))

    def css(self) -> str:
        bg, fg, panel, line = ("#16181d", "#e8e8ea", "#22252c", "#3a3e48") if self.dark else \
            ("#ffffff", "#1d1f23", "#f3f4f7", "#d5d8de")
        p = f"hsl({self.hue},65%,{55 if self.dark else 45}%)"
        r, pad = self.radius, self.pad
        return f"""
* {{ box-sizing: border-box; }}
body {{ margin:0; font-family:{self.font}; font-size:{self.size}px; background:{bg}; color:{fg}; overflow:hidden; }}
.row {{ display:flex; align-items:center; gap:{pad}px; }} .col {{ display:flex; flex-direction:column; gap:{pad}px; }}
.panel {{ background:{panel}; border:1px solid {line}; border-radius:{r}px; padding:{pad + 4}px; }}
button, .btn {{ font:inherit; padding:{pad // 2 + 3}px {pad + 6}px; border-radius:{r}px; border:1px solid {line};
  background:{panel}; color:{fg}; cursor:pointer; white-space:nowrap; }}
button.primary {{ background:{p}; color:#fff; border-color:{p}; }}
input[type=text], input[type=password], input[type=email], select, textarea {{ font:inherit; padding:{pad // 2 + 3}px;
  border:1px solid {line}; border-radius:{r}px; background:{bg}; color:{fg}; min-width:120px; }}
a {{ color:{p}; text-decoration:none; }}
.icon {{ display:inline-flex; width:{self.size + 16}px; height:{self.size + 16}px; align-items:center;
  justify-content:center; border-radius:{r}px; border:1px solid transparent; background:none; padding:0; font-size:{self.size + 2}px; }}
.tab {{ padding:{pad // 2 + 2}px {pad + 4}px; border-bottom:2px solid transparent; cursor:pointer; }}
.tab.on {{ border-bottom-color:{p}; color:{p}; }}
.side a, .side .item {{ display:block; padding:{pad // 2 + 2}px {pad}px; color:{fg}; border-radius:{r}px; }}
.toggle {{ display:inline-block; width:34px; height:18px; border-radius:9px; background:{line}; position:relative; }}
.toggle.on {{ background:{p}; }}
.toggle::after {{ content:''; position:absolute; top:2px; left:2px; width:14px; height:14px; border-radius:7px; background:#fff; }}
.toggle.on::after {{ left:18px; }}
table {{ border-collapse:collapse; width:100%; }} td, th {{ border-bottom:1px solid {line}; padding:{pad // 2 + 2}px; text-align:left; }}
.muted {{ opacity:.65; }} h1 {{ font-size:1.5em; margin:0; }} h2 {{ font-size:1.2em; margin:0; }} h3 {{ font-size:1.05em; margin:0; }}
.card {{ background:{panel}; border:1px solid {line}; border-radius:{r}px; padding:{pad + 2}px; }}
.grow {{ flex:1; }}
"""


# --------------------------------------------------------------------------------------------- components

def e(s: str) -> str:
    return html.escape(s, quote=True)


def button(text: str, primary: bool = False) -> str:
    return f'<button class="{"primary" if primary else ""}" data-t="button" data-d="{e(text)}">{e(text)}</button>'


def link(text: str) -> str:
    return f'<a href="#" data-t="link" data-d="{e(text)}">{e(text)}</a>'


def icon(name: str) -> str:
    return f'<button class="icon" aria-label="{e(name)}" data-t="icon" data-d="{e(name)}">{ICONS[name]}</button>'


def field(label: str, kind: str = "text", placeholder: str = "", inline: bool = False) -> str:
    ph = f' placeholder="{e(placeholder)}"' if placeholder else ""
    inp = f'<input type="{kind}"{ph} data-t="input" data-d="{e(label)}">'
    if inline:
        return f'<label class="row"><span>{e(label)}</span>{inp}</label>'
    return f'<label class="col" style="gap:3px"><span class="muted">{e(label)}</span>{inp}</label>'


def checkbox(label: str, checked: bool = False) -> str:
    c = " checked" if checked else ""
    return f'<label class="row" style="gap:6px"><input type="checkbox"{c} data-t="checkbox" data-d="{e(label)}">{e(label)}</label>'


def toggle(label: str, on: bool) -> str:
    return (f'<div class="row" style="justify-content:space-between"><span>{e(label)}</span>'
            f'<span class="toggle{" on" if on else ""}" data-t="toggle" data-d="{e(label)}"></span></div>')


def dropdown(label: str, options: list[str]) -> str:
    opts = "".join(f"<option>{e(o)}</option>" for o in options)
    return f'<label class="col" style="gap:3px"><span class="muted">{e(label)}</span><select data-t="dropdown" data-d="{e(label)}">{opts}</select></label>'


def tabs(names: list[str], on: int = 0) -> str:
    return '<div class="row" style="gap:2px">' + "".join(
        f'<span class="tab{" on" if i == on else ""}" data-t="tab" data-d="{e(n)}">{e(n)}</span>' for i, n in enumerate(names)) + "</div>"


def side_menu(items: list[str]) -> str:
    return '<nav class="side col" style="gap:2px">' + "".join(
        f'<span class="item" data-t="menu" data-d="{e(i)}">{e(i)}</span>' for i in items) + "</nav>"


def plain(text: str, tag: str = "span", cls: str = "") -> str:
    return f'<{tag} class="{cls}">{e(text)}</{tag}>'


# --------------------------------------------------------------------------------------------- vocab

PEOPLE = ["Ava Chen", "Liam Patel", "Noah Kim", "Mia Garcia", "Ethan Rossi", "Zoe Okafor", "Lucas Novak",
          "Iris Tanaka", "Omar Haddad", "Nora Silva", "Felix Wagner", "Priya Rao", "Leo Dubois", "Sara Lind"]
WORDS = ["Quarterly", "Roadmap", "Budget", "Launch", "Design", "Review", "Invoice", "Travel", "Hiring", "Sync",
         "Research", "Backup", "Migration", "Security", "Onboarding", "Feedback", "Release", "Planning"]
PRODUCTS = ["Trail Runner Shoe", "Ceramic Mug", "Desk Lamp", "Wool Scarf", "Noise-Cancelling Headphones",
            "Backpack 30L", "Mechanical Keyboard", "Water Bottle", "Yoga Mat", "Phone Stand", "Cast Iron Pan"]
SONGS = ["Night Drive", "Paper Moons", "Low Tide", "Golden Hour", "Static", "Northern Lights", "Echo Park",
         "Slow Motion", "Afterglow", "Blue Hour", "Wildfire", "Glass Houses"]
FILES = ["report.pdf", "notes.txt", "photo_001.jpg", "budget.xlsx", "slides.key", "design.fig", "data.csv",
         "archive.zip", "contract.docx", "logo.svg", "readme.md", "invoice_42.pdf"]
CITIES = ["Boston", "Austin", "Denver", "Seattle", "Chicago", "Miami", "Portland", "Atlanta"]


def pick(rng: random.Random, xs: list[str], k: int) -> list[str]:
    return rng.sample(xs, min(k, len(xs)))


def icons(rng: random.Random, k: int, pool: list[str] | None = None) -> str:
    pool = pool or ["settings", "search", "notifications", "mail", "help", "profile", "info", "menu", "refresh"]
    return '<div class="row" style="gap:4px">' + "".join(icon(n) for n in pick(rng, pool, k)) + "</div>"


def header(rng: random.Random, brand: str, nav: list[str], n_icons: int) -> str:
    return (f'<header class="row panel" style="border-radius:0;justify-content:space-between">'
            f'<div class="row"><h2>{e(brand)}</h2>{"".join(link(n) for n in nav)}</div>{icons(rng, n_icons)}</header>')


# --------------------------------------------------------------------------------------------- families
# Each family returns body HTML. They differ in skeleton (centred card, sidebar left/right, grid, table, ...).

def fam_login(rng: random.Random) -> str:
    brand = rng.choice(["Acme", "Northwind", "Lumen", "Orbit", "Quill"])
    extra = []
    if rng.random() < .6:
        extra.append(checkbox("Remember me", rng.random() < .5))
    if rng.random() < .5:
        extra.append(link("Forgot password?"))
    sso = "".join(button(f"Continue with {p}") for p in pick(rng, ["Google", "GitHub", "Apple", "Microsoft"], rng.randint(0, 2)))
    w = rng.randint(300, 420)
    top = rng.randint(30, 120)
    return (f'<div class="row" style="justify-content:space-between;padding:10px 20px"><h2>{brand}</h2>'
            f'<div class="row">{link("Pricing") if rng.random() < .5 else ""}{link("Sign up")}{icons(rng, rng.randint(0, 2), ["help", "info"])}</div></div>'
            f'<div style="width:{w}px;margin:{top}px auto 0" class="panel col"><h1>Sign in to {brand}</h1>'
            f'{field("Email", "email", "you@example.com")}{field("Password", "password")}'
            f'{"".join(extra)}{button("Sign in", True)}{sso}</div>')


def fam_settings(rng: random.Random) -> str:
    menu = pick(rng, ["Account", "Profile", "Notifications", "Privacy", "Billing", "Appearance", "Security",
                      "Integrations", "Language", "Accessibility"], rng.randint(4, 8))
    toggles = pick(rng, ["Email alerts", "Push notifications", "Dark mode", "Two-factor login", "Autoplay videos",
                         "Weekly digest", "Show online status", "Location access", "Sound effects"], rng.randint(2, 6))
    body = "".join(toggle(t, rng.random() < .5) for t in toggles)
    fields = "".join(field(f) for f in pick(rng, ["Display name", "Username", "Phone", "Website", "Company"], rng.randint(1, 3)))
    return (header(rng, "Settings", [], rng.randint(1, 3)) +
            f'<div class="row" style="align-items:flex-start;padding:14px;gap:18px">'
            f'<div style="width:{rng.randint(160, 220)}px">{side_menu(menu)}</div>'
            f'<div class="col grow panel"><h2>{e(menu[0])}</h2>{fields}{body}'
            f'<div class="row">{button("Save changes", True)}{button("Cancel")}</div></div></div>')


def fam_inbox(rng: random.Random) -> str:
    folders = pick(rng, ["Inbox", "Starred", "Sent", "Drafts", "Spam", "Trash", "Archive", "Important"], rng.randint(4, 7))
    rows = ""
    for p in pick(rng, PEOPLE, rng.randint(4, 8)):
        rows += f'<div class="row panel" style="padding:6px 10px"><b style="width:140px">{e(p)}</b><span class="grow muted">{e(rng.choice(WORDS))} update</span></div>'
    return (f'<div class="row" style="align-items:stretch;height:100vh">'
            f'<div class="col panel" style="width:{rng.randint(170, 230)}px;border-radius:0">{button("Compose", True)}{side_menu(folders)}</div>'
            f'<div class="col grow" style="padding:10px"><div class="row">{field("Search mail", "text", "Search mail", True)}'
            f'{icons(rng, rng.randint(1, 3), ["refresh", "more options", "settings", "filter"])}</div>{rows}</div></div>')


def fam_shop(rng: random.Random) -> str:
    prod = rng.choice(PRODUCTS)
    sizes = "".join(button(s) for s in pick(rng, ["XS", "S", "M", "L", "XL"], rng.randint(0, 5)))
    hue = rng.randint(0, 359)
    return (header(rng, rng.choice(["Shopsy", "Cartly", "Bazaar"]), pick(rng, ["Men", "Women", "Kids", "Sale", "New"], rng.randint(2, 4)), rng.randint(1, 3)) +
            f'<div class="row" style="align-items:flex-start;padding:20px;gap:24px">'
            f'<div style="width:{rng.randint(260, 380)}px;height:{rng.randint(220, 320)}px;background:hsl({hue},40%,70%);border-radius:8px"></div>'
            f'<div class="col grow"><h1>{e(prod)}</h1><span>${rng.randint(9, 299)}.{rng.randint(0, 99):02d}</span>'
            f'<div class="row">{sizes}</div>{dropdown("Quantity", ["1", "2", "3"])}'
            f'<div class="row">{button("Add to cart", True)}{icon("favorite")}{icon("share")}</div>'
            f'{tabs(pick(rng, ["Description", "Reviews", "Shipping", "Returns"], rng.randint(2, 4)))}</div></div>')


def fam_dashboard(rng: random.Random) -> str:
    cards = ""
    for w in pick(rng, ["Revenue", "Users", "Sessions", "Orders", "Churn", "Latency", "Errors", "Signups"], rng.randint(3, 6)):
        cards += f'<div class="card col"><span class="muted">{w}</span><h1>{rng.randint(1, 999)}k</h1>{link("View " + w.lower())}</div>'
    cols = rng.choice([2, 3, 4])
    return (header(rng, "Analytics", pick(rng, ["Overview", "Reports", "Live", "Exports"], rng.randint(1, 3)), rng.randint(1, 4)) +
            f'<div class="col" style="padding:14px"><div class="row">{tabs(["Today", "7 days", "30 days", "Year"], rng.randint(0, 3))}'
            f'<span class="grow"></span>{button("Export")}{button("New report", True)}</div>'
            f'<div style="display:grid;grid-template-columns:repeat({cols},1fr);gap:12px">{cards}</div></div>')


def fam_todo(rng: random.Random) -> str:
    items = ""
    for t in pick(rng, [f"{w} {x}" for w in WORDS for x in ["notes", "draft", "call", "doc"]], rng.randint(3, 8)):
        items += f'<div class="row panel">{checkbox(t, rng.random() < .3)}<span class="grow"></span>{icon("edit") if rng.random() < .3 else ""}</div>'
    return (f'<div style="max-width:{rng.randint(480, 700)}px;margin:24px auto" class="col"><div class="row"><h1>My tasks</h1>'
            f'<span class="grow"></span>{icons(rng, rng.randint(1, 2), ["settings", "more options", "filter"])}</div>'
            f'<div class="row">{field("New task", "text", "What needs doing?", True)}{button("Add", True)}</div>'
            f'{tabs(["All", "Active", "Completed"], rng.randint(0, 2))}{items}'
            f'<div class="row">{link("Clear completed")}</div></div>')


def fam_chat(rng: random.Random) -> str:
    people = pick(rng, PEOPLE, rng.randint(4, 8))
    msgs = "".join(f'<div class="card" style="align-self:{rng.choice(["flex-start", "flex-end"])};max-width:60%">{e(rng.choice(WORDS))} at {rng.randint(1, 12)}pm?</div>'
                   for _ in range(rng.randint(2, 5)))
    return (f'<div class="row" style="align-items:stretch;height:100vh">'
            f'<div class="col panel" style="width:{rng.randint(180, 240)}px;border-radius:0">{field("Search people", "text", "Search")}{side_menu(people)}</div>'
            f'<div class="col grow" style="padding:10px"><div class="row"><h2>{e(people[0])}</h2><span class="grow"></span>'
            f'{icons(rng, rng.randint(1, 3), ["info", "camera", "more options", "search"])}</div><div class="col grow">{msgs}</div>'
            f'<div class="row">{icon("attach")}{field("Message", "text", "Type a message", True)}{button("Send", True)}</div></div></div>')


def fam_files(rng: random.Random) -> str:
    files = "".join(f'<div class="card col" style="align-items:center">📄<span data-t="link" data-d="{e(f)}">{e(f)}</span></div>'
                    for f in pick(rng, FILES, rng.randint(4, 10)))
    return (header(rng, "Drive", [], rng.randint(1, 3)) +
            f'<div class="row" style="align-items:flex-start;padding:12px;gap:14px">'
            f'<div class="col" style="width:{rng.randint(150, 210)}px">{button("New folder", True)}{button("Upload")}'
            f'{side_menu(pick(rng, ["My files", "Shared", "Recent", "Starred", "Trash"], rng.randint(3, 5)))}</div>'
            f'<div class="col grow"><div class="row">{field("Search files", "text", "Search files", True)}'
            f'{icons(rng, rng.randint(1, 3), ["filter", "download", "delete", "share"])}</div>'
            f'<div style="display:grid;grid-template-columns:repeat({rng.choice([3, 4, 5])},1fr);gap:10px">{files}</div></div></div>')


# ---- held-out families: unseen skeletons (right sidebar, bottom bar, calendar grid, dense table, wizard)

def fam_checkout(rng: random.Random) -> str:
    steps = tabs(["Cart", "Shipping", "Payment", "Review"], rng.randint(0, 3))
    fields = "".join(field(f) for f in pick(rng, ["Full name", "Street address", "City", "ZIP code", "Card number",
                                                   "Expiry date", "Security code", "Phone number"], rng.randint(3, 6)))
    summary = "".join(f'<div class="row"><span class="grow">{e(p)}</span><span>${rng.randint(5, 99)}</span></div>' for p in pick(rng, PRODUCTS, rng.randint(1, 3)))
    return (f'<div class="row" style="padding:12px 20px"><h2>Checkout</h2><span class="grow"></span>{link("Back to cart")}</div>'
            f'<div class="row" style="align-items:flex-start;padding:0 20px;gap:20px;flex-direction:row-reverse">'
            f'<div class="panel col" style="width:{rng.randint(220, 300)}px"><h3>Order summary</h3>{summary}'
            f'{field("Promo code", "text", "Enter code")}{button("Apply")}</div>'
            f'<div class="col grow">{steps}{fields}{checkbox("Save this address", rng.random() < .5)}'
            f'{dropdown("Shipping method", ["Standard", "Express", "Overnight"])}'
            f'<div class="row">{button("Back")}{button("Place order", True)}</div></div></div>')


def fam_music(rng: random.Random) -> str:
    rows = "".join(f'<tr><td>{i + 1}</td><td>{e(s)}</td><td>{e(rng.choice(PEOPLE))}</td><td>{rng.randint(2, 5)}:{rng.randint(0, 59):02d}</td></tr>'
                   for i, s in enumerate(pick(rng, SONGS, rng.randint(3, 7))))
    pl = pick(rng, ["Liked songs", "Discover weekly", "Chill mix", "Workout", "Focus", "Road trip"], rng.randint(3, 6))
    ctrl = "".join(icon(n) for n in ["shuffle", "previous", rng.choice(["play", "pause"]), "next", "repeat"])
    return (f'<div class="row" style="align-items:stretch;height:calc(100vh - 70px)">'
            f'<div class="col grow" style="padding:16px"><div class="row"><h1>{e(pl[0])}</h1><span class="grow"></span>'
            f'{field("Search music", "text", "Artists, songs", True)}</div><table>{rows}</table></div>'
            f'<div class="col panel" style="width:{rng.randint(170, 230)}px;border-radius:0"><h3>Playlists</h3>{side_menu(pl)}{button("New playlist", True)}</div></div>'
            f'<div class="row panel" style="height:70px;border-radius:0;justify-content:center">{ctrl}{icon("volume")}{icon("like")}</div>')


def fam_calendar(rng: random.Random) -> str:
    days = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    cells = "".join(f'<div class="card" style="min-height:44px"><span class="muted">{d + 1}</span>'
                    + (f'<div data-t="link" data-d="{e(w)} event">{e(w)}</div>' if rng.random() < .25 else "") + "</div>"
                    for d, w in zip(range(28), [rng.choice(WORDS) for _ in range(28)]))
    head = "".join(f'<b>{d}</b>' for d in days)
    return (f'<div class="row panel" style="border-radius:0">{icon("previous")}<h2>{rng.choice(["March", "June", "October"])} 2026</h2>{icon("next")}'
            f'<span class="grow"></span>{tabs(["Day", "Week", "Month"], 2)}{button("Today")}{button("New event", True)}{icons(rng, rng.randint(0, 2), ["settings", "search", "help"])}</div>'
            f'<div style="padding:10px;display:grid;grid-template-columns:repeat(7,1fr);gap:6px">{head}{cells}</div>')


def fam_admin(rng: random.Random) -> str:
    rows = ""
    used: set[str] = set()
    for p in pick(rng, PEOPLE, rng.randint(4, 9)):
        role = rng.choice(["Admin", "Editor", "Viewer"])
        rows += (f'<tr><td>{e(p)}</td><td>{e(p.split()[0].lower())}@corp.io</td><td>{role}</td>'
                 f'<td>{rng.choice(CITIES)}</td><td><span data-t="link" data-d="Edit {e(p)}" style="color:inherit;text-decoration:underline">Edit</span></td></tr>')
        used.add(p)
    return (f'<div class="row" style="align-items:stretch;height:100vh">'
            f'<div class="col panel" style="width:{rng.randint(60, 70)}px;border-radius:0;align-items:center">{icon("home")}{icon("profile")}{icon("lock")}{icon("settings")}</div>'
            f'<div class="col grow" style="padding:14px"><div class="row"><h1>Users</h1><span class="grow"></span>'
            f'{field("Filter users", "text", "Name or email", True)}{dropdown("Role", ["All", "Admin", "Editor", "Viewer"])}'
            f'{button("Invite user", True)}</div>'
            f'<table><tr><th>Name</th><th>Email</th><th>Role</th><th>Location</th><th></th></tr>{rows}</table>'
            f'<div class="row">{button("Previous")}{button("Next")}<span class="muted">Page {rng.randint(1, 9)}</span></div></div></div>')


TRAIN_FAMILIES = {
    "login": fam_login, "settings": fam_settings, "inbox": fam_inbox, "shop": fam_shop,
    "dashboard": fam_dashboard, "todo": fam_todo, "chat": fam_chat, "files": fam_files,
}
HELDOUT_FAMILIES = {"checkout": fam_checkout, "music": fam_music, "calendar": fam_calendar, "admin": fam_admin}
ALL_FAMILIES = {**TRAIN_FAMILIES, **HELDOUT_FAMILIES}

VIEWPORTS = [(1024, 640), (960, 720), (1152, 648), (800, 600)]


def page_html(family: str, seed: int) -> tuple[str, tuple[int, int]]:
    """Deterministic HTML page + viewport for (family, seed)."""
    rng = random.Random(f"{family}:{seed}")
    theme = Theme.sample(rng)
    vp = rng.choice(VIEWPORTS)
    body = ALL_FAMILIES[family](rng)
    return f"<!doctype html><html><head><meta charset='utf-8'><style>{theme.css()}</style></head><body>{body}</body></html>", vp
