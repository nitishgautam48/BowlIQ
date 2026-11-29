import type { Metadata, Viewport } from "next";
import { GeistSans } from "geist/font/sans";
import { GeistMono } from "geist/font/mono";
import "./globals.css";
import { Providers } from "@/components/Providers";

export const metadata: Metadata = {
  title: "BowlIQ · fast-bowling biomechanics",
  description: "Film your nets session: BowlIQ finds every delivery, measures it, and turns the top fixes into a training plan.",
  manifest: "/manifest.webmanifest",
  applicationName: "BowlIQ",
  appleWebApp: { capable: true, title: "BowlIQ", statusBarStyle: "black-translucent" },
  icons: { icon: "/icons/icon-192.png", apple: "/icons/apple-touch-icon.png" },
};

export const viewport: Viewport = {
  themeColor: "#0B0F0D",
  width: "device-width",
  initialScale: 1,
  viewportFit: "cover",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en" className={`${GeistSans.variable} ${GeistMono.variable}`}>
      <head>
        <script
          // Static string (no user data): reads the saved theme before first paint to avoid a light/dark flash.
          dangerouslySetInnerHTML={{ __html: "try{var s=JSON.parse(localStorage.getItem('bowliq.settings.v1')||'{}');if(s.theme==='light')document.documentElement.dataset.theme='light'}catch(e){}" }}
        />
      </head>
      <body data-theme="dark" suppressHydrationWarning>
        <Providers>{children}</Providers>
      </body>
    </html>
  );
}
