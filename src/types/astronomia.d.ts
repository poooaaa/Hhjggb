declare module 'astronomia/kepler' {
  export function trueAnomaly(E: number, e: number): number;
  export function radius(E: number, e: number, a: number): number;
  export function kepler1(e: number, m: number, places: number): number;
  export function kepler2(e: number, m: number, places: number): number;
  export function kepler2a(e: number, m: number, places: number): number;
  export function kepler2b(e: number, m: number, places: number): number;
  export function kepler3(e: number, m: number): number;
  export function kepler4(e: number, m: number): number;
}
