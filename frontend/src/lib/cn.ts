type ClassValue = string | number | boolean | undefined | null;

export function cn(...inputs: (ClassValue | ClassValue[])[]): string {
  const classes: string[] = [];

  for (const input of inputs) {
    if (!input) continue;
    if (Array.isArray(input)) {
      classes.push(cn(...input));
    } else if (typeof input === 'string') {
      classes.push(input);
    }
  }

  return classes.join(' ');
}
