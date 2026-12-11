import { useState } from "react";
import PluginSelector from "./PluginSelector.jsx";

/** Renders a form from a plugin's JSON Schema. Scalars get native inputs; nested plugins
 *  (x-plugin-kind) get a PluginSelector; anything structured falls back to a JSON editor. */
export default function ParamForm({ schema, value, onChange }) {
  const props = Object.entries(schema?.properties ?? {});
  if (props.length === 0) return <p className="hint">No parameters.</p>;
  const set = (name, v) => onChange({ ...value, [name]: v });

  return (
    <div className="params">
      {props.map(([name, prop]) => (
        <Field key={name} name={name} prop={prop} value={value[name]} onChange={(v) => set(name, v)} />
      ))}
    </div>
  );
}

function Field({ name, prop, value, onChange }) {
  const id = `f-${name}`;
  const label = (
    <label htmlFor={id} title={prop.description}>
      {name.replaceAll("_", " ")}
    </label>
  );
  const help = prop.description ? <span className="hint">{prop.description}</span> : null;

  if (prop["x-plugin-kind"]) {
    return (
      <div className="field nested">
        {label}
        {help}
        <PluginSelector kind={prop["x-plugin-kind"]} value={value} onChange={onChange} />
      </div>
    );
  }
  if (prop.enum) {
    return (
      <div className="field">
        {label}
        <select id={id} value={String(value)} onChange={(e) => onChange(prop.type === "integer" ? Number(e.target.value) : e.target.value)}>
          {prop.enum.map((o) => (
            <option key={o} value={String(o)}>{String(o)}</option>
          ))}
        </select>
        {help}
      </div>
    );
  }
  if (prop.type === "boolean") {
    return (
      <div className="field inline">
        <input id={id} type="checkbox" checked={!!value} onChange={(e) => onChange(e.target.checked)} />
        {label}
        {help}
      </div>
    );
  }
  if (prop.type === "number" || prop.type === "integer") {
    return (
      <div className="field">
        {label}
        <input
          id={id}
          type="number"
          step={prop.type === "integer" ? 1 : "any"}
          value={value ?? ""}
          onChange={(e) => {
            const t = e.target.value;
            onChange(t === "" ? (prop.nullable ? null : "") : Number(t));
          }}
        />
        {help}
      </div>
    );
  }
  if (prop.type === "string") {
    return (
      <div className="field">
        {label}
        <input id={id} type="text" value={value ?? ""} onChange={(e) => onChange(e.target.value)} />
        {help}
      </div>
    );
  }
  return (
    <div className="field">
      {label}
      <JsonField id={id} value={value} onChange={onChange} />
      {help}
    </div>
  );
}

/** Textarea holding JSON. Only valid JSON is propagated upward; invalid text keeps the last good value. */
function JsonField({ id, value, onChange }) {
  const [text, setText] = useState(() => JSON.stringify(value));
  const [bad, setBad] = useState(false);
  return (
    <>
      <textarea
        id={id}
        rows={2}
        spellCheck={false}
        value={text}
        aria-invalid={bad}
        onChange={(e) => {
          setText(e.target.value);
          try {
            onChange(JSON.parse(e.target.value));
            setBad(false);
          } catch {
            setBad(true);
          }
        }}
      />
      {bad && <span className="hint error-text">Not valid JSON yet.</span>}
    </>
  );
}
