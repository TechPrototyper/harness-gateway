"""Gesperrter Bewerter des Eval-Harness (AP-20, DESIGN.md (h)): Aufgaben als verifiers-Taskset, bewertet in eigenem Prozess.

Das zu prüfende System liefert nur Antworten. Was als richtig gilt, steht in eingefrorenen, schreibgeschützten Fixtures; jede
Datei und der Bewerter-Code sind mit SHA-256 im Manifest verzeichnet, das Manifest hat ein Siegel, das der Betreiber vorgibt.
Siehe ``docs/eval-bewerter.md``.
"""
