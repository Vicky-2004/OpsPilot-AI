"""Unit and stdio integration tests for the MCP ticket server (Day 2 - Task 3)."""

import asyncio
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from src.mcp_server import create_support_ticket, delete_ticket, load_tickets

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SERVER_SCRIPT = str(PROJECT_ROOT / "src" / "mcp_server.py")


class TestMcpServer(unittest.TestCase):
    """Verify local ticket creation, JSON storage, validation, and MCP stdio communication."""

    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.tickets_file = Path(self.temp_dir.name) / "tickets.json"

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_create_support_ticket_generates_unique_ids_and_confirmation(self) -> None:
        with patch.dict(
            os.environ, {"OPSPILOT_TICKETS_FILE": str(self.tickets_file)}, clear=False
        ):
            first = create_support_ticket(
                title="VPN connection fails",
                description="AnyConnect shows authentication timeout on Windows.",
            )
            second = create_support_ticket(
                title="Printer not responding",
                description="3rd floor HP printer shows offline.",
            )

        self.assertTrue(first["ticket_id"].startswith("TKT-"))
        self.assertTrue(second["ticket_id"].startswith("TKT-"))
        self.assertNotEqual(first["ticket_id"], second["ticket_id"])
        self.assertEqual(first["status"], "open")
        self.assertIn(first["ticket_id"], first["message"])

    def test_json_storage_persists_tickets(self) -> None:
        with patch.dict(
            os.environ, {"OPSPILOT_TICKETS_FILE": str(self.tickets_file)}, clear=False
        ):
            created = create_support_ticket(
                title="Okta MFA reset",
                description="User got a new phone and needs MFA re-enrollment.",
            )
            stored = load_tickets()

        self.assertTrue(self.tickets_file.exists())
        self.assertEqual(len(stored), 1)
        self.assertEqual(stored[0]["ticket_id"], created["ticket_id"])
        self.assertEqual(stored[0]["title"], "Okta MFA reset")
        self.assertEqual(
            stored[0]["description"],
            "User got a new phone and needs MFA re-enrollment.",
        )
        self.assertEqual(stored[0]["status"], "open")
        self.assertIn("created_at", stored[0])

    def test_validation_and_invalid_storage_errors(self) -> None:
        with patch.dict(
            os.environ, {"OPSPILOT_TICKETS_FILE": str(self.tickets_file)}, clear=False
        ):
            with self.assertRaises(ValueError):
                create_support_ticket("", "Missing title")
            with self.assertRaises(ValueError):
                create_support_ticket("Missing description", "   ")

            self.tickets_file.write_text(json.dumps({"not": "a list"}), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_tickets()

    def test_mcp_stdio_client_server_communication(self) -> None:
        async def _run_stdio_check() -> None:
            env = os.environ.copy()
            env["OPSPILOT_TICKETS_FILE"] = str(self.tickets_file)
            server_params = StdioServerParameters(
                command=sys.executable,
                args=[SERVER_SCRIPT],
                env=env,
            )

            with open(os.devnull, "w", encoding="utf-8") as devnull:
                async with stdio_client(server_params, errlog=devnull) as (
                    read_stream,
                    write_stream,
                ):
                    async with ClientSession(read_stream, write_stream) as session:
                        await session.initialize()

                        tools_response = await session.list_tools()
                        tool_names = [tool.name for tool in tools_response.tools]
                        self.assertEqual(tool_names, ["create_support_ticket"])

                        result = await session.call_tool(
                            "create_support_ticket",
                            arguments={
                                "title": "Laptop battery swelling",
                                "description": "Need urgent hardware replacement.",
                            },
                        )
                        self.assertFalse(result.is_error)
                        payload = result.structured_content
                        self.assertIsNotNone(payload)
                        self.assertTrue(payload["ticket_id"].startswith("TKT-"))
                        self.assertIn(payload["ticket_id"], payload["message"])

                        # Validation errors returned cleanly via MCP error response.
                        bad_result = await session.call_tool(
                            "create_support_ticket",
                            arguments={"title": "   ", "description": "Valid description"},
                        )
                        self.assertTrue(bad_result.is_error)

        asyncio.run(_run_stdio_check())

        saved = json.loads(self.tickets_file.read_text(encoding="utf-8"))
        self.assertEqual(len(saved), 1)
        self.assertEqual(saved[0]["title"], "Laptop battery swelling")

    def test_delete_ticket_removes_only_selected_ticket(self) -> None:
        with patch.dict(
            os.environ, {"OPSPILOT_TICKETS_FILE": str(self.tickets_file)}, clear=False
        ):
            first = create_support_ticket("Ticket One", "First ticket description.")
            second = create_support_ticket("Ticket Two", "Second ticket description.")
            third = create_support_ticket("Ticket Three", "Third ticket description.")

            result = delete_ticket(second["ticket_id"])
            remaining = load_tickets()

        self.assertEqual(result["ticket_id"], second["ticket_id"])
        self.assertIn(second["ticket_id"], result["message"])
        self.assertEqual(
            [ticket["ticket_id"] for ticket in remaining],
            [first["ticket_id"], third["ticket_id"]],
        )

    def test_delete_ticket_handles_missing_id_and_storage_errors(self) -> None:
        with patch.dict(
            os.environ, {"OPSPILOT_TICKETS_FILE": str(self.tickets_file)}, clear=False
        ):
            with self.assertRaises(ValueError):
                delete_ticket("")
            with self.assertRaises(ValueError):
                delete_ticket("   ")
            with self.assertRaises(ValueError):
                delete_ticket("TKT-MISSING")
            self.assertFalse(self.tickets_file.exists())

            # Existing empty JSON storage should raise ValueError and stay empty.
            self.tickets_file.write_text("[]", encoding="utf-8")
            with self.assertRaises(ValueError):
                delete_ticket("TKT-MISSING")
            self.assertEqual(load_tickets(), [])

            created = create_support_ticket("Keep me", "Do not remove existing ticket.")
            with self.assertRaises(ValueError):
                delete_ticket("TKT-NOTFOUND")
            self.assertEqual(
                [ticket["ticket_id"] for ticket in load_tickets()],
                [created["ticket_id"]],
            )

            with patch(
                "src.mcp_server.save_tickets", side_effect=OSError("Disk write failed")
            ):
                with self.assertRaises(OSError):
                    delete_ticket(created["ticket_id"])

            self.tickets_file.write_text(json.dumps({"not": "a list"}), encoding="utf-8")
            with self.assertRaises(ValueError):
                delete_ticket(created["ticket_id"])

            self.tickets_file.write_text("{corrupt json", encoding="utf-8")
            with self.assertRaises(json.JSONDecodeError):
                delete_ticket(created["ticket_id"])


if __name__ == "__main__":
    unittest.main()
