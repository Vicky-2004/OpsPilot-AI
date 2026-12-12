"""Unit tests for UI helper functions in src/ui_helpers.py."""

import unittest

from src.ui_helpers import (
    build_theme_css,
    compute_ticket_stats,
    filter_tickets,
    format_chat_export,
)


class TestUiHelpers(unittest.TestCase):
    """Verify theme CSS generation, chat export formatting, and ticket helpers."""

    def test_build_theme_css_dark_mode_uses_dark_palette(self) -> None:
        css = build_theme_css(dark_mode=True)

        self.assertIn("--opspilot-bg: #0B1020;", css)
        self.assertIn("--opspilot-sidebar-bg: #080D18;", css)
        self.assertIn("--opspilot-card-bg: #111A2E;", css)
        self.assertIn("--opspilot-input-bg: #1B2740;", css)
        self.assertIn("--opspilot-accent: #6366F1;", css)
        self.assertIn("--opspilot-accent-secondary: #8B5CF6;", css)
        self.assertIn("--opspilot-success: #22C55E;", css)
        self.assertIn("--opspilot-warning: #F59E0B;", css)
        self.assertIn("--opspilot-text: #F8FAFC;", css)
        self.assertNotIn("#4F46E5", css)

    def test_build_theme_css_light_mode_uses_light_palette(self) -> None:
        css = build_theme_css(dark_mode=False)

        self.assertIn("--opspilot-bg: #F8FAFC;", css)
        self.assertIn("--opspilot-sidebar-bg: #FFFFFF;", css)
        self.assertIn("--opspilot-card-bg: #FFFFFF;", css)
        self.assertIn("--opspilot-surface-bg: #F1F5F9;", css)
        self.assertIn("--opspilot-border: #E2E8F0;", css)
        self.assertIn("--opspilot-input-border: #CBD5E1;", css)
        self.assertIn("--opspilot-info-bg: #EFF6FF;", css)
        self.assertIn("--opspilot-info-text: #1E3A8A;", css)
        self.assertIn("--opspilot-accent: #4F46E5;", css)
        self.assertIn("--opspilot-accent-secondary: #7C3AED;", css)
        self.assertIn("--opspilot-text: #0F172A;", css)
        self.assertIn('.stApp [data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"]', css)
        self.assertIn('[data-testid="stFileUploaderDropzone"] button', css)
        self.assertIn('.stApp [data-testid="stAppViewContainer"] [data-testid="stChatInput"] > div', css)
        self.assertIn('.stApp [data-testid="stAppViewContainer"] [data-testid="stSelectbox"] [role="group"]', css)
        self.assertIn('body div[data-testid="stSelectboxVirtualDropdown"]', css)
        self.assertIn('.stApp .st-key-ticket_empty_card [data-testid="stAlertContainer"]', css)
        self.assertIn('.stApp [data-testid="stAlertContainer"]:has([data-testid="stAlertContentInfo"])', css)
        self.assertIn('.stApp .st-key-hero_banner,', css)
        self.assertIn('.stApp .st-key-auth_hero {', css)
        self.assertIn('[data-testid="stFormSubmitButton"] button', css)
        self.assertIn('[data-testid="stHeadingWithActionElements"]', css)
        self.assertIn('.stApp .st-key-hero_banner [data-testid="stMarkdownContainer"],', css)
        self.assertIn('margin-bottom: 0;', css)
        self.assertIn('overflow: visible;', css)
        self.assertNotIn("opspilot-hero-tagline", css)
        self.assertIn('.stApp [data-testid="stButton"] button:disabled', css)
        self.assertIn('body div[data-testid="stTooltipContent"]', css)
        self.assertIn('body div[data-testid="stToast"]', css)
        self.assertIn('div[class*="st-key-ticket_card_"]', css)
        self.assertIn('div[class*="st-key-citation_card_"]', css)
        self.assertNotIn("#0B1020", css)

    def test_format_chat_export_includes_roles_messages_and_citations(self) -> None:
        messages = [
            {"role": "user", "content": "How do I connect to VPN?"},
            {
                "role": "assistant",
                "content": "Open Cisco AnyConnect and log in with SSO.",
                "sources": [
                    {"source": "vpn_guide.pdf", "page": 2, "file_type": "pdf"},
                    {"source": "faq.txt", "file_type": "txt"},
                ],
            },
            {
                "role": "assistant",
                "content": "Support ticket TKT-1234ABCD created successfully.",
            },
        ]

        exported = format_chat_export(messages)

        self.assertIn("OpsPilot AI - Chat Export", exported)
        self.assertIn("[1] User (Question):", exported)
        self.assertIn("How do I connect to VPN?", exported)
        self.assertIn("[2] Assistant (Answer):", exported)
        self.assertIn("Open Cisco AnyConnect and log in with SSO.", exported)
        self.assertIn("Sources:", exported)
        self.assertIn("vpn_guide.pdf (Page 2)", exported)
        self.assertIn("- faq.txt", exported)
        self.assertIn("[3] Assistant (Answer):", exported)
        self.assertIn("Support ticket TKT-1234ABCD created successfully.", exported)

    def test_format_chat_export_handles_empty_and_missing_citations(self) -> None:
        empty_export = format_chat_export([])
        self.assertIn("No messages in this conversation.", empty_export)

        none_export = format_chat_export(None)
        self.assertIn("No messages in this conversation.", none_export)

        no_sources_export = format_chat_export(
            [{"role": "assistant", "content": "Hello!", "sources": None}]
        )
        self.assertIn("Hello!", no_sources_export)
        self.assertNotIn("Sources:", no_sources_export)

    def test_filter_tickets_by_keyword_and_status(self) -> None:
        tickets = [
            {
                "ticket_id": "TKT-1001",
                "title": "Laptop not starting",
                "description": "Power button blinks but screen stays black.",
                "status": "open",
                "created_at": "2026-12-09T10:00:00+00:00",
            },
            {
                "ticket_id": "TKT-1002",
                "title": "VPN password reset",
                "description": "User locked out of Cisco AnyConnect.",
                "status": "closed",
                "created_at": "2026-12-09T11:00:00+00:00",
            },
            {
                "ticket_id": "TKT-1003",
                "title": "Wi-Fi keeps dropping",
                "description": "Laptop disconnects on 3rd floor.",
                "status": "open",
                "created_at": "2026-12-09T12:00:00+00:00",
            },
        ]

        # Empty search with "All" returns all tickets
        self.assertEqual(len(filter_tickets(tickets, "", "All")), 3)

        # Status filter is case-insensitive
        open_tickets = filter_tickets(tickets, status_filter="Open")
        self.assertEqual([t["ticket_id"] for t in open_tickets], ["TKT-1001", "TKT-1003"])

        # Keyword matches title, description, or ticket_id case-insensitively
        vpn_match = filter_tickets(tickets, search_query="anyconnect")
        self.assertEqual([t["ticket_id"] for t in vpn_match], ["TKT-1002"])

        id_match = filter_tickets(tickets, search_query="tkt-1003")
        self.assertEqual([t["ticket_id"] for t in id_match], ["TKT-1003"])

        # Combined keyword + status filter
        laptop_open = filter_tickets(tickets, search_query="laptop", status_filter="open")
        self.assertEqual([t["ticket_id"] for t in laptop_open], ["TKT-1001", "TKT-1003"])

        # Space-separated label "In Progress" matches stored status "in_progress"
        progress_tickets = filter_tickets(
            tickets
            + [
                {
                    "ticket_id": "TKT-1004",
                    "title": "Replacing SSD",
                    "status": "in_progress",
                }
            ],
            status_filter="In Progress",
        )
        self.assertEqual([t["ticket_id"] for t in progress_tickets], ["TKT-1004"])

    def test_filter_tickets_handles_empty_and_missing_fields_safely(self) -> None:
        self.assertEqual(filter_tickets([]), [])
        self.assertEqual(filter_tickets(None, search_query="vpn", status_filter="open"), [])

        incomplete_tickets = [
            {"ticket_id": "TKT-2001", "title": None, "status": "open"},
            {"title": "Printer offline"},
        ]

        all_results = filter_tickets(incomplete_tickets)
        self.assertEqual(len(all_results), 2)

        printer_results = filter_tickets(incomplete_tickets, search_query="printer")
        self.assertEqual(len(printer_results), 1)
        self.assertEqual(printer_results[0]["title"], "Printer offline")

    def test_compute_ticket_stats_counts_and_finds_latest_ticket(self) -> None:
        tickets = [
            {
                "ticket_id": "TKT-0001",
                "title": "Old issue",
                "status": "closed",
                "created_at": "2026-12-08T09:00:00+00:00",
            },
            {
                "ticket_id": "TKT-0003",
                "title": "Newest issue",
                "status": "OPEN",
                "created_at": "2026-12-09T15:30:00+00:00",
            },
            {
                "ticket_id": "TKT-0002",
                "title": "Middle issue",
                "status": "open",
                "created_at": "2026-12-09T10:00:00+00:00",
            },
        ]

        stats = compute_ticket_stats(tickets)
        self.assertEqual(
            stats,
            {
                "total_tickets": 3,
                "open_tickets": 2,
                "latest_ticket_id": "TKT-0003",
            },
        )

    def test_compute_ticket_stats_handles_empty_and_missing_timestamps(self) -> None:
        self.assertEqual(
            compute_ticket_stats([]),
            {"total_tickets": 0, "open_tickets": 0, "latest_ticket_id": "N/A"},
        )
        self.assertEqual(
            compute_ticket_stats(None),
            {"total_tickets": 0, "open_tickets": 0, "latest_ticket_id": "N/A"},
        )

        no_timestamp_tickets = [
            {"ticket_id": "TKT-A", "status": "open"},
            {"ticket_id": "TKT-B", "status": "closed"},
        ]
        self.assertEqual(
            compute_ticket_stats(no_timestamp_tickets),
            {"total_tickets": 2, "open_tickets": 1, "latest_ticket_id": "TKT-B"},
        )


if __name__ == "__main__":
    unittest.main()
