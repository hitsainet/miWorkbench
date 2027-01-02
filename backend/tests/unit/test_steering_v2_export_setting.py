"""057 FTASKS 3.8: `steering_v2_export_enabled` is off by default, and `steering_documents.export_version`, the
function every steering-document writer will ask, answers "1" while it is off.

What this does NOT test: that the export routes ask it. No route writes v2 in phase A; the routes are wired to
`export_version`, with a test on each route's answer, in 057 FTASKS 8.3.
"""
from types import SimpleNamespace

from src.core.config import Settings
from src.schemas.steering_documents import export_version


def test_the_setting_is_off_by_default():
    assert Settings.model_fields["steering_v2_export_enabled"].default is False


def test_no_writer_emits_v2_while_off():
    assert export_version(SimpleNamespace(steering_v2_export_enabled=False)) == "1"
    assert export_version(SimpleNamespace()) == "1"


def test_on_means_v2():
    assert export_version(SimpleNamespace(steering_v2_export_enabled=True)) == "2"
