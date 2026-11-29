"use client";
/* Animated "how to film" guide: a top-down pitch with the camera square to the crease, and the side view the camera
   sees, the bowler running through the frame. CSS animation (stops under prefers-reduced-motion). */
const TIPS: [string, string][] = [
  ["Side-on", "Square to the popping crease, on the bowler's off side or leg side."],
  ["10 m away", "Far enough that the whole body fits from the last strides to follow-through."],
  ["Hip height", "About 1 m off the ground, on a tripod: no zoom, no panning."],
  ["60 fps or more", "120 or 240 fps (slow motion) is even better: BowlIQ reads the real frame rate."],
  ["Good light", "Daylight or bright nets lights keep the arm sharp at release."],
];

export function FilmingGuide({ compact = false }: { compact?: boolean }) {
  return (
    <div className="col" style={{ gap: 16 }}>
      <div className="row" style={{ gap: 16, alignItems: "stretch" }}>
        <figure style={{ margin: 0, flex: "1 1 240px" }}>
          <svg viewBox="0 0 260 200" width="100%" role="img" aria-label="Top view: the camera stands 10 metres from the pitch, square to the popping crease, at hip height.">
            <rect x="0" y="0" width="260" height="200" rx="12" fill="var(--s2)" />
            <rect x="110" y="10" width="40" height="180" fill="color-mix(in srgb, var(--gtx) 18%, var(--s2))" stroke="var(--line2)" />
            <line x1="104" y1="140" x2="156" y2="140" stroke="var(--tx)" strokeWidth="2" />
            <line x1="114" y1="156" x2="146" y2="156" stroke="var(--tx)" strokeWidth="1" />
            {[124, 130, 136].map((x) => <circle key={x} cx={x} cy={156} r={2} fill="var(--tx)" />)}
            <text x="160" y="143" fontSize="9" fill="var(--mu)">popping crease</text>
            <g className="fg-run"><circle cx="130" cy="190" r="6" fill="var(--atx)" /></g>
            <line x1="40" y1="140" x2="104" y2="140" stroke="var(--gtx)" strokeDasharray="4 4" />
            <text x="48" y="132" fontSize="10" fill="var(--gtx)">10 m</text>
            <g transform="translate(22 132)">
              <rect x="0" y="0" width="18" height="14" rx="3" fill="var(--gtx)" />
              <path d="M18 4 l8 -4 v14 l-8 -4z" fill="var(--gtx)" />
            </g>
            <path d="M40 140 L104 100 M40 140 L104 180" stroke="var(--gtx)" strokeOpacity=".35" />
            <text x="12" y="170" fontSize="9" fill="var(--mu)">camera, hip height</text>
          </svg>
          <figcaption className="xs mu" style={{ marginTop: 4 }}>From above</figcaption>
        </figure>
        <figure style={{ margin: 0, flex: "1 1 240px" }}>
          <svg viewBox="0 0 260 200" width="100%" role="img" aria-label="What the camera sees: the whole bowler, side-on, from the last strides to the follow-through, inside the frame.">
            <rect x="0" y="0" width="260" height="200" rx="12" fill="#0d0f12" />
            <rect x="14" y="14" width="232" height="172" rx="6" fill="none" stroke="var(--gtx)" strokeDasharray="6 5" />
            <line x1="14" y1="168" x2="246" y2="168" stroke="#2a2f36" strokeWidth="2" />
            <g className="fg-bowler" fill="none" stroke="#ECEDEE" strokeWidth="5" strokeLinecap="round">
              <circle cx="0" cy="-78" r="9" fill="#ECEDEE" stroke="none" />
              <path d="M0 -68 L4 -32" />
              <path className="fg-arm" d="M2 -62 L-12 -84 L-6 -104" />
              <path d="M2 -62 L18 -48 L26 -32" />
              <path d="M4 -32 L-10 -6 L-22 0" />
              <path d="M4 -32 L22 -12 L28 0" />
            </g>
            <text x="20" y="30" fontSize="10" fill="var(--gtx)">whole body in frame</text>
          </svg>
          <figcaption className="xs mu" style={{ marginTop: 4 }}>What the camera sees</figcaption>
        </figure>
      </div>
      {!compact && (
        <ul className="col" style={{ gap: 8, margin: 0, padding: 0, listStyle: "none" }}>
          {TIPS.map(([k, v]) => (
            <li key={k} className="row" style={{ gap: 10, flexWrap: "nowrap", alignItems: "flex-start" }}>
              <span className="dot" style={{ background: "var(--gtx)", marginTop: 7 }} /><span><b>{k}.</b> <span className="mu">{v}</span></span>
            </li>
          ))}
        </ul>
      )}
      <style>{`
        .fg-bowler{transform:translate(40px,168px);animation:fgRun 3.2s ease-in-out infinite}
        .fg-run{animation:fgDot 3.2s ease-in-out infinite}
        .fg-arm{transform-origin:2px -62px;animation:fgArm 3.2s ease-in-out infinite}
        @keyframes fgRun{0%{transform:translate(40px,168px)}70%{transform:translate(170px,168px)}100%{transform:translate(200px,168px)}}
        @keyframes fgDot{0%{transform:translateY(0)}70%{transform:translateY(-44px)}100%{transform:translateY(-52px)}}
        @keyframes fgArm{0%,55%{transform:rotate(0)}75%{transform:rotate(200deg)}100%{transform:rotate(300deg)}}
      `}</style>
    </div>
  );
}
