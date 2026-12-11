// Build initial parameter values from a plugin's JSON Schema (served by the backend).
export function defaultsFromSchema(schema) {
  const out = {};
  for (const [name, prop] of Object.entries(schema?.properties ?? {})) {
    if ("default" in prop) out[name] = structuredClone(prop.default);
    else if (prop.nullable) out[name] = null;
    else if (prop.enum) out[name] = prop.enum[0];
    else if (prop.type === "boolean") out[name] = false;
    else if (prop.type === "number" || prop.type === "integer") out[name] = 0;
    else if (prop.type === "array") out[name] = [];
    else if (prop.type === "object") out[name] = {};
    else out[name] = "";
  }
  return out;
}

// A plugin reference as sent to the API.
export function initialRef(entry, preset) {
  return { id: entry.id, params: { ...defaultsFromSchema(entry.params_schema), ...(preset?.params ?? {}) } };
}
