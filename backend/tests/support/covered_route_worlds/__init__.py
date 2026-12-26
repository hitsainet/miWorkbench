"""Second worlds for the covered-route cases (debt 7, operator decision 2026-12-19).

A covered route's own case runs on one world (`covered_route_cases.OVERRIDES`); a list its answer leaves empty there is
a typed item model no served instance was compared with (finding 8). Where the route fills that list only in another
valid world (a gate with a warning, a demo that has runs, a report with profiles), a module here adds that world as a
further operator case: `covered_route_cases.WORLDS[key][name] = Override(...)`. Each world is real: its rows are
written as the app writes them, and the route answers its own status on them.
"""
from tests.support.covered_route_worlds import misc, probes, jlens  # noqa: F401
