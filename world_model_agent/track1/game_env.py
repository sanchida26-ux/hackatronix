"""
game_env.py
A tiny custom text-adventure environment.
Rooms, items, a locked door, and a win condition.
Deliberately simple so you can fully explain every line to judges.
"""

class GameEnv:
    def __init__(self):
        self.rooms = {
            "hallway": {
                "desc": "You are in a dim hallway. Doors lead to the kitchen and the bedroom.",
                "exits": {"kitchen": "kitchen", "bedroom": "bedroom"},
                "items": [],
            },
            "kitchen": {
                "desc": "A dusty kitchen. There is a rusty knife on the table. A door leads back to the hallway.",
                "exits": {"hallway": "hallway"},
                "items": ["knife"],
            },
            "bedroom": {
                "desc": "A small bedroom. A golden key glints on the nightstand. There is a locked door to the study. A door leads back to the hallway.",
                "exits": {"hallway": "hallway", "study": "study_locked"},
                "items": ["golden key"],
            },
            "study": {
                "desc": "A quiet study. Dusty bookshelves line the walls. A door leads back to the bedroom.",
                "exits": {"bedroom": "bedroom"},
                "items": [],
            },
        }
        self.current_room = "hallway"
        self.inventory = []
        self.study_unlocked = False
        self.done = False

    def look(self):
        return self.rooms[self.current_room]["desc"]

    def step(self, action: str) -> str:
        """
        Accepts a free-text action like:
        'go kitchen', 'go bedroom', 'take knife', 'take golden key',
        'unlock study', 'go study'
        Returns the game's text response.
        """
        action = action.strip().lower()
        room = self.rooms[self.current_room]

        # movement
        if action.startswith("go "):
            target = action[3:].strip()

            if self.current_room == "bedroom" and target == "study":
                if not self.study_unlocked:
                    return "The door to the study is locked. You need a key."
                self.current_room = "study"
                self._check_win()
                return self.look()

            if target in room["exits"]:
                self.current_room = room["exits"][target]
                self._check_win()
                return self.look()
            return f"You can't go to '{target}' from here."

        # take item
        if action.startswith("take "):
            item = action[5:].strip()
            if item in room["items"]:
                room["items"].remove(item)
                self.inventory.append(item)
                return f"You picked up the {item}."
            return f"There is no {item} here."

        # unlock
        if action.startswith("unlock"):
            if self.current_room != "bedroom":
                return "There is nothing to unlock here."
            if "golden key" in self.inventory:
                self.study_unlocked = True
                return "You unlock the door to the study with the golden key."
            return "You don't have a key."

        return "Nothing happens."

    def _check_win(self):
        if self.current_room == "study" and "golden key" in self.inventory:
            self.done = True

    def is_done(self):
        return self.done
