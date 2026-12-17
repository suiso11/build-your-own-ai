import unittest

from computer_agent import BoundsError, ComputerUseAgent, NoFocusedField, Screen, UIElement


def login_screen():
    def submit(screen):
        user = screen.find("username").value
        password = screen.find("password").value
        status = screen.find("status")
        if user == "alice" and password == "secret":
            status.text = f"Welcome, {user}"
            return True
        status.text = "Login failed"
        return False

    return Screen(30, 10, [
        UIElement("title", "label", 1, 0, 10, 1, text="Login"),
        UIElement("username", "field", 1, 2, 12, 1),
        UIElement("password", "field", 1, 4, 12, 1),
        UIElement("login", "button", 1, 6, 8, 2, text="Log in", on_click=submit),
        UIElement("status", "label", 10, 6, 15, 1, text=""),
    ])


class ComputerAgentTest(unittest.TestCase):
    def test_out_of_bounds_rejected(self):
        agent = ComputerUseAgent(login_screen())
        with self.assertRaises(BoundsError):
            agent.click(30, 0)
        with self.assertRaises(BoundsError):
            agent.move(-1, 5)
        self.assertEqual(agent.trace, [])

    def test_click_focuses_field_and_typing_updates_value(self):
        screen = login_screen()
        agent = ComputerUseAgent(screen)
        username = screen.find("username")
        agent.click(*username.center())
        self.assertIs(screen.focused, username)
        agent.type("alice")
        self.assertEqual(username.value, "alice")
        agent.click(*screen.find("password").center())
        agent.type("pw")
        self.assertEqual(screen.find("password").value, "pw")

    def test_typing_without_focus_rejected(self):
        agent = ComputerUseAgent(login_screen())
        with self.assertRaises(NoFocusedField):
            agent.type("alice")

    def test_trace_recorded(self):
        screen = login_screen()
        agent = ComputerUseAgent(screen)
        x, y = screen.find("username").center()
        agent.move(x, y)
        agent.click(x, y)
        agent.type("bob")
        self.assertEqual([e["action"] for e in agent.trace], ["move", "click", "type"])
        self.assertEqual(agent.trace[1]["target"], "username")
        self.assertEqual(agent.trace[1]["focused"], "username")
        self.assertEqual(agent.trace[2]["field"], "username")

    def test_scripted_agent_solves_login_task(self):
        screen = login_screen()
        agent = ComputerUseAgent(screen)
        ux, uy = screen.find("username").center()
        px, py = screen.find("password").center()
        bx, by = screen.find("login").center()
        results = agent.run([
            ("click", ux, uy), ("type", "alice"),
            ("click", px, py), ("type", "secret"),
            ("click", bx, by),
        ])
        self.assertTrue(results[-1])
        self.assertEqual(screen.find("status").text, "Welcome, alice")
        self.assertIsNone(screen.focused)

    def test_screenshot_and_snapshot(self):
        screen = login_screen()
        agent = ComputerUseAgent(screen)
        grid = agent.screenshot()
        self.assertEqual(len(grid), 10)
        self.assertTrue(all(len(row) == 30 for row in grid))
        self.assertEqual(grid[0][1], "L")
        agent.click(5, 2)
        self.assertEqual(agent.screenshot()[2][1], "*")
        snap = {e["name"]: e for e in agent.snapshot()}
        self.assertTrue(snap["username"]["focused"])


if __name__ == "__main__":
    unittest.main()
