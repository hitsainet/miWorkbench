/**
 * A view's rule fields in the view-columns editor (ENH-014 PW3c FR-3c.12, sweep B 39): the text column rules read
 * when it differs from the view's input column, and the producer rule-verdict columns the view carries. Each is
 * declared once. The PATCH carries exactly the fields filled in: a text column alone sends only `text_column`, the
 * rule columns alone only `rule_columns`. A refusal (the set not in the view's manifest listing, a second
 * declaration) shows in the reports' refusal notice.
 */
import { useState } from 'react';

import type { ViewRuleFields } from '../../api/behaviourDetectors';
import { useBehaviourDetectorsStore } from '../../stores/behaviourDetectorsStore';
import type { ProbeDataset } from '../../types/probeMonitor';

interface Props {
  view: ProbeDataset;
  onSaved: () => void;
}

export function ViewRuleFieldsEditor({ view, onSaved }: Props) {
  const { updateViewRuleFields, busy } = useBehaviourDetectorsStore();
  const [textColumn, setTextColumn] = useState('');
  const [ruleMatch, setRuleMatch] = useState('');
  const [ruleVeto, setRuleVeto] = useState('');
  const [ruleSetId, setRuleSetId] = useState('');
  const [ruleSetDigest, setRuleSetDigest] = useState('');

  const anyRule = [ruleMatch, ruleVeto, ruleSetId, ruleSetDigest].some((v) => v.trim());
  const ruleComplete = !!ruleMatch.trim() && !!ruleSetId.trim() && !!ruleSetDigest.trim();
  const canSave = !busy && (!!textColumn.trim() || anyRule) && (!anyRule || ruleComplete);

  async function save() {
    const fields: ViewRuleFields = {};
    if (textColumn.trim()) fields.text_column = textColumn.trim();
    if (anyRule) {
      fields.rule_columns = { rule_match: ruleMatch.trim(), rule_set_id: ruleSetId.trim(), rule_set_digest: ruleSetDigest.trim() };
      if (ruleVeto.trim()) fields.rule_columns.rule_veto = ruleVeto.trim();
    }
    if (await updateViewRuleFields(view.id, fields)) {
      setTextColumn('');
      setRuleMatch('');
      setRuleVeto('');
      setRuleSetId('');
      setRuleSetDigest('');
      onSaved();
    }
  }

  const input = 'bg-slate-900';
  return (
    <fieldset className="space-y-1 text-xs text-slate-300" aria-label={`Rule fields of ${view.name}`}>
      <legend className="text-slate-400">Rule fields of {view.name} (each declared once)</legend>
      <p data-testid="view-rule-fields">
        Text column: {view.text_column ?? `not declared (rules read ${view.input_column})`}; rule columns:{' '}
        {view.rule_columns
          ? `${view.rule_columns.rule_match}${view.rule_columns.rule_veto ? `, veto ${view.rule_columns.rule_veto}` : ''} from ${view.rule_columns.rule_set_id}`
          : 'not declared'}
      </p>
      <div className="flex flex-wrap gap-1">
        <label>
          Text column <input aria-label="Text column" value={textColumn} onChange={(e) => setTextColumn(e.target.value)} className={input} />
        </label>
        <label>
          Rule match column <input aria-label="Rule match column" value={ruleMatch} onChange={(e) => setRuleMatch(e.target.value)} className={input} />
        </label>
        <label>
          Rule veto column <input aria-label="Rule veto column" placeholder="optional" value={ruleVeto} onChange={(e) => setRuleVeto(e.target.value)} className={input} />
        </label>
        <label>
          Rule set id <input aria-label="Rule set id" placeholder="name@version" value={ruleSetId} onChange={(e) => setRuleSetId(e.target.value)} className={input} />
        </label>
        <label>
          Rule set digest <input aria-label="Rule set digest" placeholder="sha256" value={ruleSetDigest} onChange={(e) => setRuleSetDigest(e.target.value)} className={input} />
        </label>
        <button type="button" className="underline" disabled={!canSave} onClick={() => void save()}>
          Declare rule fields on {view.name}
        </button>
      </div>
      {anyRule && !ruleComplete ? (
        <p className="text-amber-300">Rule columns need the match column, the rule set id and its digest.</p>
      ) : null}
    </fieldset>
  );
}
