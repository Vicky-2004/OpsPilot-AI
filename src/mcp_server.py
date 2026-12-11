"""Minimal local MCP server with a single IT support ticket creation tool."""

import json
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path

from mcp.server import MCPServer

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_TICKETS_FILE = BASE_DIR / "data" / "tickets.json"

# Create the official MCP server instance.
mcp = MCPServer("OpsPilotTickets")


def get_tickets_file() -> Path:
    """Return the local JSON file path used to store demo support tickets."""
    custom_path = os.getenv("OPSPILOT_TICKETS_FILE", "").strip()
    if custom_path:
        return Path(custom_path)
    return DEFAULT_TICKETS_FILE


def generate_ticket_id() -> str:
    """Generate a simple unique ticket ID such as 'TKT-A1B2C3D4'."""
    return f"TKT-{uuid.uuid4().hex[:8].upper()}"


def load_tickets(tickets_file: Path | None = None) -> list[dict[str, str]]:
    """Read existing tickets from the local JSON file."""
    path = tickets_file or get_tickets_file()
    if not path.exists():
        return []

    raw_text = path.read_text(encoding="utf-8").strip()
    if not raw_text:
        return []

    data = json.loads(raw_text)
    if not isinstance(data, list):
        raise ValueError("Tickets storage file must contain a JSON list.")
    return data


def save_tickets(
    tickets: list[dict[str, str]],
    tickets_file: Path | None = None,
) -> None:
    """Write the ticket list to the local JSON file."""
    path = tickets_file or get_tickets_file()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(tickets, indent=2), encoding="utf-8")


def delete_ticket(
    ticket_id: str,
    tickets_file: Path | None = None,
) -> dict[str, str]:
    """Delete a single ticket by ID from the local JSON storage."""
    clean_ticket_id = str(ticket_id or "").strip()
    if not clean_ticket_id:
        raise ValueError("Ticket ID cannot be empty.")

    tickets = load_tickets(tickets_file=tickets_file)
    remaining_tickets: list[dict[str, str]] = []
    deleted = False

    for ticket in tickets:
        current_id = (
            str(ticket.get("ticket_id") or "").strip()
            if isinstance(ticket, dict)
            else ""
        )
        # Remove only the selected ticket and keep all other tickets untouched.
        if not deleted and current_id == clean_ticket_id:
            deleted = True
            continue
        remaining_tickets.append(ticket)

    if not deleted:
        raise ValueError(f"Ticket '{clean_ticket_id}' was not found.")

    save_tickets(remaining_tickets, tickets_file=tickets_file)
    return {
        "ticket_id": clean_ticket_id,
        "message": f"Support ticket {clean_ticket_id} deleted successfully.",
    }


@mcp.tool()
def create_support_ticket(title: str, description: str) -> dict[str, str]:
    """Create an IT support ticket locally and return its ID and confirmation."""
    clean_title = (title or "").strip()
    clean_description = (description or "").strip()

    if not clean_title:
        raise ValueError("Ticket title cannot be empty.")
    if not clean_description:
        raise ValueError("Ticket description cannot be empty.")

    ticket_id = generate_ticket_id()
    ticket = {
        "ticket_id": ticket_id,
        "title": clean_title,
        "description": clean_description,
        "status": "open",
        "created_at": datetime.now(timezone.utc).isoformat(),
    }

    tickets = load_tickets()
    tickets.append(ticket)
    save_tickets(tickets)

    return {
        "ticket_id": ticket_id,
        "title": clean_title,
        "status": "open",
        "message": f"Support ticket {ticket_id} created successfully.",
    }


if __name__ == "__main__":
    mcp.run(transport="stdio")
