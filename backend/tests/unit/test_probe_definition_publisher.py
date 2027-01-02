"""Publishing a definition to HuggingFace (033 4.1, 4.4).

⚠ THREE THINGS HERE WOULD EACH BE INVISIBLE UNTIL SOMEONE ELSE LOST DATA OR TRUST:

  * **the manifest merge.** A publisher that writes its own list silently deletes every probe
    someone else published to the same repo. Nobody notices until a consumer looks for a probe that
    used to be there.
  * **the README's "what has NOT been checked".** A reader who takes "detects on unseen tasks" for
    "is reliable on my traffic" will over-trust the probe, and the document is the only place that
    can say otherwise.
  * **the token.** A credential written to a row, a task result or a log line is readable by anyone
    who can list tasks.

MUTATION CONTROLS (each verified to fail this file):
  P1  the manifest is replaced instead of merged            → the merge tests
  P2  the merge drops entries it does not recognise         → the preservation test
  P3  the README's "not checked" section removed            → the honesty tests
  P4  the discovery tag removed from the front matter       → the tag test
  P5  `base_model` dropped from the front matter            → the base-model test
  P6  the token written into `published`                    → the secrecy tests
  P7  `upload_folder` sends fewer than three files          → the payload test
  P8  `published` is replaced rather than appended          → the history test
"""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.services.probe_definition_publisher import (
    DISCOVERY_TAG,
    MANIFEST_NAME,
    README_NAME,
    ProbePublishFailed,
    manifest_entry,
    merge_manifest,
    publish,
    render_readme,
)


def _definition(name="probe-a", rung=2, acknowledged=False):
    from tests.unit.test_probe_definition import definition

    body = definition()
    body["name"] = name
    body["evidence"]["rung"] = rung
    if rung < 2 or acknowledged:
        body["evidence"]["acknowledgement"] = {
            "by": "sean",
            "at": "2026-09-26T12:00:00+00:00",
            "reason": "exploratory monitor on a narrow concept; not used for gating",
        }
    return body


class TestTheManifestMergeNeverDeletes:
    def test_a_first_publication_starts_the_list(self):
        merged = merge_manifest(None, {"name": "a"})
        assert [item["name"] for item in merged["probes"]] == ["a"]
        assert merged["last_action"] == "appended"
        assert merged["kind"] == "mistudio.probe-manifest/v1"

    def test_a_new_name_is_appended_and_the_others_survive(self):
        existing = {"probes": [{"name": "a"}, {"name": "b"}]}
        merged = merge_manifest(existing, {"name": "c"})
        assert [item["name"] for item in merged["probes"]] == ["a", "b", "c"]
        assert merged["last_action"] == "appended"

    def test_the_same_name_is_REPLACED_not_duplicated(self):
        existing = {"probes": [{"name": "a", "rung": 1}, {"name": "b"}]}
        merged = merge_manifest(existing, {"name": "a", "rung": 3})
        names = [item["name"] for item in merged["probes"]]
        assert names == ["a", "b"]
        assert merged["last_action"] == "replaced"
        assert next(i for i in merged["probes"] if i["name"] == "a")["rung"] == 3

    def test_entries_this_publisher_did_not_write_are_PRESERVED_verbatim(self):
        """A repo accumulates probes from several sessions and possibly several people."""
        stranger = {"name": "somebody-elses", "invented_field": 42}
        merged = merge_manifest({"probes": [stranger]}, {"name": "mine"})
        assert stranger in merged["probes"]

    def test_a_malformed_manifest_is_treated_as_absent_rather_than_fatal(self):
        """Refusing to publish because someone hand-edited the manifest would strand the probe."""
        merged = merge_manifest({"probes": "not a list"}, {"name": "a"})
        assert [item["name"] for item in merged["probes"]] == ["a"]
        merged = merge_manifest(["a", "list"], {"name": "a"})
        assert [item["name"] for item in merged["probes"]] == ["a"]

    def test_the_order_is_stable(self):
        """Two publications in either order produce the same manifest, so a repo's history shows
        content changes rather than reordering."""
        one = merge_manifest({"probes": [{"name": "b"}]}, {"name": "a"})
        two = merge_manifest({"probes": [{"name": "a"}]}, {"name": "b"})
        assert [i["name"] for i in one["probes"]] == [i["name"] for i in two["probes"]]


class TestTheManifestEntrySummarises:
    def test_it_carries_what_a_consumer_scans_before_downloading(self):
        entry = manifest_entry(_definition(), "probe-a.probe.json")
        for field in ("name", "file", "base_model", "model_revision", "layer", "basis", "rule",
                      "rung", "rung_language", "mean_auroc", "evaluation_sets"):
            assert field in entry, field

    def test_the_mean_auroc_is_over_the_evaluations(self):
        body = _definition()
        body["evidence"]["evaluations"] = [
            dict(body["evidence"]["evaluations"][0], auroc=0.9),
            dict(body["evidence"]["evaluations"][0], auroc=0.7),
        ]
        assert manifest_entry(body, "x.json")["mean_auroc"] == 0.8

    def test_no_evaluations_gives_None_not_zero(self):
        """0.0 would read as "measured at chance"; None reads as "not measured"."""
        body = _definition(rung=1)
        body["evidence"]["evaluations"] = []
        assert manifest_entry(body, "x.json")["mean_auroc"] is None

    def test_an_acknowledged_export_says_so_in_the_summary(self):
        entry = manifest_entry(_definition(rung=1), "x.json")
        assert entry["acknowledged_below_rung2"] is True

    def test_a_rung_2_export_does_not_claim_an_acknowledgement(self):
        assert manifest_entry(_definition(rung=2), "x.json")["acknowledged_below_rung2"] is False


class TestTheReadmeIsHonest:
    def test_it_has_the_discovery_tag_in_its_front_matter(self):
        text = render_readme(_definition(), {"probes": []})
        assert text.startswith("---")
        assert f"  - {DISCOVERY_TAG}" in text

    def test_it_names_the_base_model(self):
        """`base_model` is what HuggingFace uses to link the probe to the model it reads."""
        text = render_readme(_definition(), {"probes": []})
        assert "base_model: meta-llama/Llama-3.1-8B-Instruct" in text

    def test_it_states_what_has_been_checked(self):
        text = render_readme(_definition(), {"probes": []})
        assert "## What has been checked" in text
        assert "resid_post" in text

    def test_it_states_what_has_NOT_been_checked(self):
        text = render_readme(_definition(), {"probes": []})
        assert "## What has NOT been checked" in text
        assert "Causality" in text, "the correlational caveat is the load-bearing one"
        assert "Your traffic" in text

    def test_a_rung_2_probe_is_told_it_has_no_judge_comparison(self):
        text = render_readme(_definition(rung=2), {"probes": []})
        assert "judge" in text.lower()

    def test_a_rung_3_probe_is_NOT_told_that(self):
        """The control: if the caveat were unconditional it would say nothing about this probe."""
        body = _definition(rung=3)
        body["evidence"]["judge"] = {
            "model": "Qwen2.5-7B-Instruct", "prompt_version": "stakes-rating/v1",
            "per_set_auroc": {"mt_balanced": 0.8},
        }
        text = render_readme(body, {"probes": []})
        assert "has not been measured against an LLM judge" not in text

    def test_a_below_rung_2_export_carries_its_acknowledgement_and_who_made_it(self):
        text = render_readme(_definition(rung=1), {"probes": []})
        assert "Held-out generalisation" in text
        assert "sean" in text
        assert "exploratory monitor" in text

    def test_the_evaluation_table_reports_the_confidence_interval(self):
        text = render_readme(_definition(), {"probes": []})
        assert "| set | distribution | AUROC | 95% CI |" in text
        assert "mt_balanced" in text

    def test_it_points_at_the_published_schema_and_the_tolerance(self):
        text = render_readme(_definition(), {"probes": []})
        assert "probe-definition-v1.json" in text
        assert "test_vectors" in text

    def test_a_new_card_links_the_schema_in_the_renamed_public_repository(self):
        """042 FR-042.39 (FTASKS 15.8): a card written from P4 on links the schema file in the public
        repository under its NEW name. The schema's own `$id` stays frozen (DR-04) and published cards
        are not rewritten. The names come from the export's `repo` records, never typed here."""
        from tests.support import legacy_export as le
        from tests.support import workflow_gates as wg

        export = le.load()
        public = wg.owners_in(wg.load_workflows(), "docker-images.yml", "build")
        assert len(public) == 1
        old, new = wg.this_repo_pairs(export)[next(iter(public))]
        text = render_readme(_definition(), {"probes": []})
        link = f"(https://raw.githubusercontent.com/{new}/main/docs/schemas/probe-definition-v1.json)"
        assert text.count(link) == 1, [line for line in text.splitlines() if "raw.githubusercontent" in line]
        assert f"raw.githubusercontent.com/{old}/" not in text
        # The link names a file this repository publishes on its mirror.
        assert (le.REPO_ROOT / "docs" / "schemas" / "probe-definition-v1.json").is_file()


class _FakeApi:
    """Records what would have been sent."""

    def __init__(self, existing_manifest=None, sha="c" * 40):
        self.existing_manifest = existing_manifest
        self.created = None
        self.uploaded = None
        self._sha = sha
        self.calls = []

    def create_repo(self, **kwargs):
        self.created = kwargs
        self.calls.append(("create_repo", kwargs))

    def upload_folder(self, **kwargs):
        self.uploaded = kwargs
        self.calls.append(("upload_folder", kwargs))

    def model_info(self, repo_id):
        return SimpleNamespace(sha=self._sha)

    def hf_hub_download(self, repo_id, filename, repo_type="model"):
        if self.existing_manifest is None:
            raise FileNotFoundError(filename)
        import tempfile

        handle = tempfile.NamedTemporaryFile("w", suffix=".json", delete=False)
        json.dump(self.existing_manifest, handle)
        handle.close()
        return handle.name


class _Db:
    def __init__(self, probe):
        self.probe = probe
        self.commits = 0

    def query(self, _model):
        return self

    def filter(self, *_args):
        return self

    def first(self):
        return self.probe

    def commit(self):
        self.commits += 1


@pytest.fixture()
def built(tmp_path, monkeypatch):
    """A probe row whose definition is on disk."""
    from src.services import probe_definition_publisher as publisher

    path = tmp_path / "pm_x.probe.json"
    path.write_text(json.dumps(_definition()))
    monkeypatch.setattr(
        publisher, "settings",
        SimpleNamespace(resolve_data_path=lambda _p: path, data_dir=str(tmp_path)),
    )
    probe = SimpleNamespace(
        id="pm_x", definition_path=str(path), definition_sha256="d" * 64, published=[]
    )
    return _Db(probe), probe, tmp_path


class TestThePublishPayload:
    def test_it_uploads_exactly_three_files(self, built):
        db, probe, tmp_path = built
        api = _FakeApi()
        publish(db, "pm_x", repo_id="owner/probes", api=api, token="hf_secret")
        folder = Path(api.uploaded["folder_path"])
        names = sorted(item.name for item in folder.iterdir())
        assert names == sorted(["probe-a.probe.json", MANIFEST_NAME, README_NAME]), names

    def test_the_repo_is_created_private_by_default(self, built):
        db, _probe, _tmp = built
        api = _FakeApi()
        publish(db, "pm_x", repo_id="owner/probes", api=api, token="t")
        assert api.created["private"] is True
        assert api.created["exist_ok"] is True

    def test_the_commit_message_names_the_probe_and_its_rung(self, built):
        db, _probe, _tmp = built
        api = _FakeApi()
        publish(db, "pm_x", repo_id="owner/probes", api=api, token="t")
        assert "probe-a" in api.uploaded["commit_message"]
        assert "rung 2" in api.uploaded["commit_message"]

    def test_an_existing_manifest_is_merged_not_overwritten(self, built):
        db, _probe, _tmp = built
        api = _FakeApi(existing_manifest={"probes": [{"name": "someone-elses"}]})
        result = publish(db, "pm_x", repo_id="owner/probes", api=api, token="t")
        manifest = json.loads((Path(api.uploaded["folder_path"]) / MANIFEST_NAME).read_text())
        names = [item["name"] for item in manifest["probes"]]
        assert "someone-elses" in names and "probe-a" in names
        assert result["probes_in_repo"] == 2
        assert result["manifest_action"] == "appended"

    def test_the_result_carries_the_revision_and_a_url(self, built):
        db, _probe, _tmp = built
        api = _FakeApi(sha="e" * 40)
        result = publish(db, "pm_x", repo_id="owner/probes", api=api, token="t")
        assert result["revision"] == "e" * 40
        assert result["url"].startswith("https://huggingface.co/owner/probes/")

    def test_publication_history_is_APPENDED(self, built):
        """A probe published privately and later publicly has two publications; the first does not
        stop existing."""
        db, probe, _tmp = built
        publish(db, "pm_x", repo_id="owner/private", api=_FakeApi(), token="t", private=True)
        publish(db, "pm_x", repo_id="owner/public", api=_FakeApi(), token="t", private=False)
        assert [entry["repo_id"] for entry in probe.published] == ["owner/private", "owner/public"]
        assert [entry["private"] for entry in probe.published] == [True, False]

    def test_no_built_definition_is_refused(self, built):
        db, probe, _tmp = built
        probe.definition_path = None
        with pytest.raises(ProbePublishFailed) as caught:
            publish(db, "pm_x", repo_id="owner/probes", api=_FakeApi(), token="t")
        assert "build it before publishing" in str(caught.value)

    def test_a_missing_probe_is_refused(self, built):
        db, _probe, _tmp = built
        db.probe = None
        with pytest.raises(ProbePublishFailed):
            publish(db, "pm_x", repo_id="owner/probes", api=_FakeApi(), token="t")


class TestAV2DefinitionShipsItsWeightsFile:
    """069 FR-069.12 (FTASKS 7.2): a v2 document and its weights file go up in ONE commit, the manifest lists both,
    and a file that does not hash to the document's SHA-256 is never uploaded.

    Control (0xcc/reviews/069_implementation_controls_2026-12-27.md, section `build`): the `stage_large_file` call
    removed from `publish` → `test_v2_uploads_both_files` red."""

    @pytest.fixture()
    def v2_built(self, tmp_path, monkeypatch):
        import hashlib

        from src.services import probe_definition_files as files_service
        from src.services import probe_definition_publisher as publisher
        from tests.unit.test_probe_definition_v2 import v2_document

        weights = b"\x00" * 8 + b"{}" + b"\x01" * 4000
        name = "pm_v2.weights.safetensors"
        (tmp_path / name).write_bytes(weights)
        document = v2_document(path=name, sha256=hashlib.sha256(weights).hexdigest())
        document["name"] = "probe-v2"
        document["head"]["weights_file"]["bytes"] = len(weights)
        path = tmp_path / "pm_v2.probe.json"
        path.write_text(json.dumps(document, indent=2))
        fake = SimpleNamespace(resolve_data_path=lambda _p: path, data_dir=str(tmp_path))
        monkeypatch.setattr(publisher, "settings", fake)
        monkeypatch.setattr(files_service, "settings", fake)
        probe = SimpleNamespace(id="pm_v2", definition_path=str(path), definition_sha256="d" * 64, published=[])
        return _Db(probe), probe, tmp_path, weights, name

    def test_v2_uploads_both_files(self, v2_built):
        import hashlib

        db, _probe, _tmp, weights, name = v2_built
        api = _FakeApi()
        publish(db, "pm_v2", repo_id="owner/probes", api=api, token="t")
        uploads = [call for call in api.calls if call[0] == "upload_folder"]
        assert len(uploads) == 1, "one commit carries the document AND its weights file"
        folder = Path(api.uploaded["folder_path"])
        names = sorted(item.name for item in folder.iterdir())
        assert names == sorted(["probe-v2.probe.json", name, MANIFEST_NAME, README_NAME]), names
        assert (folder / name).read_bytes() == weights
        manifest = json.loads((folder / MANIFEST_NAME).read_text())
        entry = next(item for item in manifest["probes"] if item["name"] == "probe-v2")
        assert entry["file"] == "probe-v2.probe.json"
        assert entry["weights_file"] == {"file": name, "sha256": hashlib.sha256(weights).hexdigest(),
                                         "bytes": len(weights)}

    def test_a_weights_file_that_does_not_match_is_never_uploaded(self, v2_built):
        db, _probe, tmp_path, _weights, name = v2_built
        (tmp_path / name).write_bytes(b"something else entirely")
        api = _FakeApi()
        with pytest.raises(ProbePublishFailed, match="definition_weights_mismatch"):
            publish(db, "pm_v2", repo_id="owner/probes", api=api, token="t")
        assert api.uploaded is None and api.created is None


class TestABarrierShipsThreeFiles:
    """070 FTASKS 10.4: a steerable barrier definition goes up with its weights file AND its steer-parity sidecar in
    ONE commit; the manifest pins both; a sidecar that does not hash to its pin is never uploaded.

    Control (0xcc/reviews/070_implementation_controls_<date>.md, 070-B3): the sidecar's `stage_large_file` call in
    `_stage_binary_files` removed → `test_barrier_uploads_three_files` red."""

    @pytest.fixture()
    def barrier_built(self, tmp_path, monkeypatch):
        import hashlib

        from src.services import probe_definition_files as files_service
        from src.services import probe_definition_publisher as publisher
        from tests.unit.test_probe_definition_v2 import barrier_document

        weights = b"\x00" * 8 + b"{}" + b"\x01" * 4000
        parity = b"\x00" * 8 + b"{}" + b"\x02" * 900
        document = barrier_document(steering=True)
        document["name"] = "probe-barrier"
        document["head"]["weights_file"].update(path="pm_b.weights.safetensors",
                                                sha256=hashlib.sha256(weights).hexdigest(), bytes=len(weights))
        document["steering"]["parity_file"].update(path="pm_b.steer-parity.safetensors",
                                                   sha256=hashlib.sha256(parity).hexdigest(), bytes=len(parity))
        (tmp_path / "pm_b.weights.safetensors").write_bytes(weights)
        (tmp_path / "pm_b.steer-parity.safetensors").write_bytes(parity)
        path = tmp_path / "pm_b.probe.json"
        path.write_text(json.dumps(document, indent=2, default=str))
        fake = SimpleNamespace(resolve_data_path=lambda _p: path, data_dir=str(tmp_path))
        monkeypatch.setattr(publisher, "settings", fake)
        monkeypatch.setattr(files_service, "settings", fake)
        probe = SimpleNamespace(id="pm_b", definition_path=str(path), definition_sha256="d" * 64, published=[])
        return _Db(probe), tmp_path, weights, parity

    def test_barrier_uploads_three_files(self, barrier_built, monkeypatch):
        import hashlib

        from src.services import probe_definition_publisher as publisher

        db, _tmp, weights, parity = barrier_built
        staged = []
        real_stage = publisher.stage_large_file
        monkeypatch.setattr(publisher, "stage_large_file",
                            lambda source, target: (staged.append(Path(source).name), real_stage(source, target)))
        api = _FakeApi()
        publish(db, "pm_b", repo_id="owner/probes", api=api, token="t")
        uploads = [call for call in api.calls if call[0] == "upload_folder"]
        assert len(uploads) == 1, "one commit carries the document, the weights file and the sidecar"
        assert staged == ["pm_b.weights.safetensors", "pm_b.steer-parity.safetensors"], staged
        folder = Path(api.uploaded["folder_path"])
        names = sorted(item.name for item in folder.iterdir())
        assert names == sorted(["probe-barrier.probe.json", "pm_b.weights.safetensors",
                                "pm_b.steer-parity.safetensors", MANIFEST_NAME, README_NAME]), names
        assert (folder / "pm_b.steer-parity.safetensors").read_bytes() == parity
        # 070 follow-up: BESIDE the definition, under the name its pin states (miServer 056's Hub import fetches
        # `<dir of the definition>/<steering.parity_file.path>`).
        shipped = json.loads((folder / "probe-barrier.probe.json").read_bytes())
        assert (folder / shipped["steering"]["parity_file"]["path"]).read_bytes() == parity
        manifest = json.loads((folder / MANIFEST_NAME).read_text())
        entry = next(item for item in manifest["probes"] if item["name"] == "probe-barrier")
        assert entry["weights_file"] == {"file": "pm_b.weights.safetensors",
                                         "sha256": hashlib.sha256(weights).hexdigest(), "bytes": len(weights)}
        assert entry["parity_file"] == {"file": "pm_b.steer-parity.safetensors",
                                        "sha256": hashlib.sha256(parity).hexdigest(), "bytes": len(parity)}

    def test_a_sidecar_that_does_not_match_is_never_uploaded(self, barrier_built):
        db, tmp_path, _weights, _parity = barrier_built
        (tmp_path / "pm_b.steer-parity.safetensors").write_bytes(b"flipped")
        api = _FakeApi()
        with pytest.raises(ProbePublishFailed, match="definition_weights_mismatch"):
            publish(db, "pm_b", repo_id="owner/probes", api=api, token="t")
        assert api.uploaded is None and api.created is None


class TestTheTokenIsNeverPersistedOrLogged:
    SECRET = "hf_thisisasecrettoken1234567890"

    def test_it_does_not_reach_the_row(self, built):
        db, probe, _tmp = built
        publish(db, "pm_x", repo_id="owner/probes", api=_FakeApi(), token=self.SECRET)
        assert self.SECRET not in json.dumps(probe.published)

    def test_it_does_not_reach_the_result(self, built):
        db, _probe, _tmp = built
        result = publish(db, "pm_x", repo_id="owner/probes", api=_FakeApi(), token=self.SECRET)
        assert self.SECRET not in json.dumps(result)

    def test_it_does_not_reach_the_uploaded_files(self, built):
        db, _probe, _tmp = built
        api = _FakeApi()
        publish(db, "pm_x", repo_id="owner/probes", api=api, token=self.SECRET)
        folder = Path(api.uploaded["folder_path"])
        for item in folder.iterdir():
            assert self.SECRET not in item.read_text(), item.name

    def test_it_does_not_reach_the_logs(self, built, caplog):
        import logging

        db, _probe, _tmp = built
        with caplog.at_level(logging.DEBUG):
            publish(db, "pm_x", repo_id="owner/probes", api=_FakeApi(), token=self.SECRET)
        assert self.SECRET not in caplog.text
        assert "***" in caplog.text, "the redaction should be visible, so a reader knows one was used"

    def test_the_caplog_assertion_could_fail(self, built, caplog):
        """The control: caplog must actually capture this module's records, or the secrecy test
        above passes because nothing was captured at all."""
        import logging

        db, _probe, _tmp = built
        with caplog.at_level(logging.INFO):
            publish(db, "pm_x", repo_id="owner/probes", api=_FakeApi(), token="t")
        assert "published to owner/probes" in caplog.text


class TestThePublishedBytesAreTheBuiltBytes:
    """⚠ THEY WERE NOT, AND 33 TESTS IN THIS FILE DID NOT NOTICE.

    `publish` read the definition, parsed it to a dict, and wrote
    `json.dumps(definition, indent=2) + "\\n"` into the outbox. Python's separators differ from
    pydantic's, so the file served by the Hub was a DIFFERENT byte string from the one built:

        row's recorded sha   3713fe5a…      what the Hub actually served   be7e9d6a…

    Verified against the real Hub during 033 acceptance 8.3, not inferred.

    **A consumer verifying the download against the digest in its provenance would have found a
    mismatch on every published probe** — and would have had no way to tell whether the file was
    corrupt, the digest wrong, or their own pipeline at fault.

    This is the builder's three-independent-serialisations defect one layer further out, and the
    tests missed it the same way: every assertion here parsed the uploaded JSON and compared
    FIELDS. A comparison of parsed structures cannot see a difference in bytes, which is precisely
    what a digest describes.
    """

    def test_the_uploaded_file_is_byte_identical_to_the_source(self, built):
        db, probe, tmp_path = built
        api = _FakeApi()
        source = Path(probe.definition_path).read_bytes()
        publish(db, "pm_x", repo_id="owner/probes", api=api, token="t")
        uploaded = (Path(api.uploaded["folder_path"]) / "probe-a.probe.json").read_bytes()
        assert uploaded == source, (
            "the published file must be the built file; anything else makes the recorded digest "
            "describe a document nobody can download"
        )

    def test_the_manifest_pins_the_digest_of_those_bytes(self, built):
        import hashlib

        db, probe, tmp_path = built
        api = _FakeApi()
        source = Path(probe.definition_path).read_bytes()
        publish(db, "pm_x", repo_id="owner/probes", api=api, token="t")
        manifest = json.loads(
            (Path(api.uploaded["folder_path"]) / MANIFEST_NAME).read_text()
        )
        entry = manifest["probes"][0]
        assert entry["sha256"] == hashlib.sha256(source).hexdigest()

    def test_the_readme_states_the_same_digest_as_the_manifest(self, built):
        """Two places stating a digest must not be able to state two digests."""
        db, _probe, _tmp = built
        api = _FakeApi()
        publish(db, "pm_x", repo_id="owner/probes", api=api, token="t")
        folder = Path(api.uploaded["folder_path"])
        manifest = json.loads((folder / MANIFEST_NAME).read_text())
        readme = (folder / README_NAME).read_text()
        assert manifest["probes"][0]["sha256"] in readme

    def test_a_manifest_entry_without_a_digest_says_so_rather_than_guessing(self):
        from src.services.probe_definition_publisher import _definition_sha256

        assert _definition_sha256({"probes": []}, {"name": "probe-a"}) == "not recorded"


class TestTheReadmeTellsAConsumerWhatToScore:
    """⚠ THE MODEL CARD IS READ FIRST AND IT NEVER MENTIONED `token_ids`.

    It said "Reproduce `test_vectors` before trusting an implementation" and stopped there. Measured
    on this estate: scoring the `messages` a document carries misses its recorded score by up to
    **1.153** — 23x the stated tolerance — on every vector, while the recorded `token_ids` reproduce
    exactly.

    So a consumer following the card's own instruction fails on all sixteen and concludes its
    implementation is broken. The card is the last place that can prevent that.
    """

    def _readme(self, **test_vectors):
        from src.services.probe_definition_publisher import manifest_entry, render_readme

        definition = _definition()
        definition["test_vectors"] = {**definition.get("test_vectors", {}), **test_vectors}
        manifest = {"probes": [manifest_entry(definition, "probe-a.probe.json", sha256="a" * 64)]}
        return render_readme(definition, manifest)

    def test_it_names_the_authoritative_field(self):
        readme = self._readme(authoritative_input="token_ids")
        assert "Score `token_ids`, not `messages`" in readme
        assert "authoritative_input" in readme

    def test_a_FALSE_round_trip_is_stated_plainly(self):
        readme = self._readme(
            authoritative_input="token_ids", messages_reproduce_token_ids=False
        )
        assert "do NOT reproduce the token ids" in readme
        assert "means nothing about" in readme  # a mismatch is not the consumer's fault

    def test_a_TRUE_round_trip_says_starting_from_messages_is_safe(self):
        readme = self._readme(
            authoritative_input="token_ids", messages_reproduce_token_ids=True
        )
        assert "reproduce the token ids exactly" in readme

    def test_NOT_CHECKED_is_its_own_sentence(self):
        """Three states, three sentences. Collapsing "unchecked" into "false" overclaims."""
        readme = self._readme(
            authoritative_input="token_ids", messages_reproduce_token_ids=None
        )
        assert "did not check" in readme
        assert "do NOT reproduce" not in readme

    def test_the_manifest_carries_the_same_two_facts(self):
        from src.services.probe_definition_publisher import manifest_entry

        definition = _definition()
        definition["test_vectors"] = {
            **definition.get("test_vectors", {}),
            "authoritative_input": "token_ids",
            "messages_reproduce_token_ids": False,
        }
        entry = manifest_entry(definition, "probe-a.probe.json", sha256="a" * 64)
        assert entry["authoritative_input"] == "token_ids"
        assert entry["messages_reproduce_token_ids"] is False


class TestThePublishedCopyStatesItsIdentity:
    """Feature 039 FR-21 (E6): the manifest entry, the README and the `published` record carry the
    detector digest, the decision digest and the decision revision; the shipped bytes are the built
    bytes, untouched."""

    D, E = "d" * 64, "e" * 64

    def _with_identity(self, built, identity):
        db, probe, tmp_path = built
        body = _definition()
        if identity is not None:
            body["identity"] = identity
        path = Path(probe.definition_path)
        path.write_text(json.dumps(body))
        return db, probe, path.read_bytes()

    def test_a_built_identity_reaches_manifest_readme_and_record(self, built):
        identity = {"algorithm": "mistudio.probe-identity/1", "detector_digest": self.D,
                    "decision_digest": self.E, "decision_revision": 3}
        db, probe, shipped = self._with_identity(built, identity)
        api = _FakeApi()
        publish(db, "pm_x", repo_id="owner/probes", api=api, token="t")
        folder = Path(api.uploaded["folder_path"])
        entry = json.loads((folder / MANIFEST_NAME).read_text())["probes"][0]
        assert {k: entry[k] for k in ("detector_digest", "decision_digest", "decision_revision",
                                      "identity_source")} == {
            "detector_digest": self.D, "decision_digest": self.E, "decision_revision": 3,
            "identity_source": "built"}
        readme = (folder / README_NAME).read_text()
        assert f"| detector digest | `{self.D}` |" in readme
        assert f"| decision digest | `{self.E}` |" in readme
        assert "| decision revision | `3` |" in readme
        record = probe.published[-1]
        assert (record["detector_digest"], record["decision_digest"], record["decision_revision"]) == (
            self.D, self.E, 3)
        assert (folder / "probe-a.probe.json").read_bytes() == shipped, "the shipped bytes changed"

    def test_a_pre_039_file_carries_the_recomputed_values(self, built):
        """E6 (a): a file built before 039 has no identity block; the manifest states the values the
        read surfaces recomputed for it, labelled `recomputed` — and the file is shipped unchanged."""
        db, probe, shipped = self._with_identity(built, None)
        probe.definition_build = {"resolved": {"detector_digest": self.D, "decision_digest": self.E,
                                               "decision_revision": None,
                                               "identity_source": "recomputed"}}
        probe.decision_digest = self.E
        probe.decision_snapshot = {"decision": {}, "digest": self.E}
        probe.calibration_history = [{"revision": 1}, {"revision": 2}]
        api = _FakeApi()
        publish(db, "pm_x", repo_id="owner/probes", api=api, token="t")
        folder = Path(api.uploaded["folder_path"])
        entry = json.loads((folder / MANIFEST_NAME).read_text())["probes"][0]
        assert (entry["detector_digest"], entry["decision_digest"], entry["decision_revision"],
                entry["identity_source"]) == (self.D, self.E, 2, "recomputed")
        assert (folder / "probe-a.probe.json").read_bytes() == shipped

    def test_nothing_recorded_reads_not_recorded(self, built):
        db, _probe, _shipped = self._with_identity(built, None)
        api = _FakeApi()
        publish(db, "pm_x", repo_id="owner/probes", api=api, token="t")
        folder = Path(api.uploaded["folder_path"])
        entry = json.loads((folder / MANIFEST_NAME).read_text())["probes"][0]
        assert entry["identity_source"] == "not_recorded" and entry["detector_digest"] is None
        assert "| detector digest | not recorded |" in (folder / README_NAME).read_text()
