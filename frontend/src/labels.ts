// User-facing names for internal identifiers.

const FLAG_NAMES: Record<string, string> = {
  pains: 'PAINS', F_count: 'Fluorine', Cl_count: 'Chlorine', Br_count: 'Bromine', I_count: 'Iodine',
}

export function flagName(name: string): string {
  if (FLAG_NAMES[name]) return FLAG_NAMES[name]
  const s = name.replace(/_/g, ' ')
  return s.charAt(0).toUpperCase() + s.slice(1)
}

export const element = (halogenColumn: string) => halogenColumn.replace('_count', '')

// The filter.csv row `ring,[R]`: shown as its own criterion (any / with a ring / acyclic), not as an
// unwanted structure, and not as a badge, since nearly every molecule has a ring.
export const RING_FLAG = 'ring'

const STAGES: Record<string, string> = {
  s2: 'Remove duplicate structures',
  s3: 'Fingerprints',
  s4: 'Similarity search (GPU)',
  s5: 'Clustering',
  s6: 'Merge identical fingerprints',
  s7: 'Properties and structure flags',
  s8: 'Write and publish the library',
}

export function stageName(stage: string): string {
  return stage.startsWith('s1:') ? `Read ${stage.slice(3)}` : STAGES[stage] ?? stage
}

export const REJECT_REASONS: Record<string, string> = {
  parse_error: 'not a valid structure',
  inorganic: 'no carbon left (inorganic)',
  missing_smiles: 'empty SMILES cell',
  no_molblock: 'no structure block',
  standardize_error: 'standardization failed',
  roundtrip_error: 'SMILES could not be re-read',
  empty: 'nothing left after cleaning',
}

export const CLEAN_ACTIONS: Record<string, string> = {
  none: 'Standardized',
  desalted: 'Salt removed',
  largest_fragment: 'Largest fragment kept',
}

export const DELIMITERS: Record<string, string> = {
  tab: 'Tab', comma: 'Comma', semicolon: 'Semicolon', pipe: 'Vertical bar', whitespace: 'Spaces or tabs',
}
