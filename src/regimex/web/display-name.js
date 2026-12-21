// The API counts Unicode code points after NFC normalization.
export function displayName(value, kind) {
  if (/[\p{Cc}\p{Cf}\p{Cs}]/u.test(value))
    throw new Error("Remove control or invisible formatting characters from the name.");
  const name = value.trim().normalize("NFC");
  if (Array.from(name).length > 120)
    throw new Error("Use at most 120 characters for the " + kind + " name.");
  return name || null;
}
