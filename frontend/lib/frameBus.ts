/* A tiny publish/subscribe channel for "the main video player is showing analysis frame N". The 3D body follows it
   without the whole results page re-rendering on every video frame. One channel per analysis id. */
type Listener = (frame: number, playing: boolean) => void;
const channels = new Map<string, Set<Listener>>();

export function publishFrame(id: string, frame: number, playing: boolean): void {
  channels.get(id)?.forEach((l) => l(frame, playing));
}

export function subscribeFrame(id: string, l: Listener): () => void {
  let set = channels.get(id);
  if (!set) { set = new Set(); channels.set(id, set); }
  set.add(l);
  return () => { set!.delete(l); };
}
