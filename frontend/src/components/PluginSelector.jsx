import { useState } from "react";
import { useCatalog } from "../hooks/useCatalog.jsx";
import { initialRef } from "../lib/schema.js";
import ParamForm from "./ParamForm.jsx";

const CATALOG_KEY = { generator: "generators", statistic: "statistics", distribution: "distributions" };

/** Pick a plugin, optionally load a preset, and edit its parameters.
 *  Works for every plugin kind, including plugins that did not exist when the UI was written. */
export default function PluginSelector({ kind, value, onChange }) {
  const { catalog } = useCatalog();
  const entries = catalog[CATALOG_KEY[kind]];
  const entry = entries.find((e) => e.id === value.id) ?? entries[0];
  const [formKey, setFormKey] = useState(0); // remount the form when params are replaced wholesale

  const choose = (id) => {
    onChange(initialRef(entries.find((e) => e.id === id)));
    setFormKey((k) => k + 1);
  };
  const applyPreset = (label) => {
    const preset = entry.presets.find((p) => p.label === label);
    if (!preset) return;
    onChange(initialRef(entry, preset));
    setFormKey((k) => k + 1);
  };

  return (
    <div className="plugin">
      <select aria-label={`${kind} type`} value={entry.id} onChange={(e) => choose(e.target.value)}>
        {entries.map((e) => (
          <option key={e.id} value={e.id}>{e.display_name}</option>
        ))}
      </select>
      {entry.presets.length > 0 && (
        <select aria-label="presets" value="" onChange={(e) => applyPreset(e.target.value)}>
          <option value="">Load a preset…</option>
          {entry.presets.map((p) => (
            <option key={p.label} value={p.label}>{p.label}</option>
          ))}
        </select>
      )}
      <p className="hint">{entry.description}</p>
      <ParamForm
        key={`${entry.id}-${formKey}`}
        schema={entry.params_schema}
        value={value.params}
        onChange={(params) => onChange({ id: entry.id, params })}
      />
    </div>
  );
}
