import QRCode from "qrcode";

/**
 * Zero-network, browser-safe offline QR SVG generator for disconnected
 * phone-to-HQ PF1 packet handoff (works completely offline in airplane mode).
 */

export interface OfflineQrOptions {
  errorCorrectionLevel?: "L" | "M" | "Q" | "H";
  margin?: number;
  darkColor?: string;
  lightColor?: string;
}

function escapeXmlText(input: string): string {
  return input
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&apos;");
}

function buildFallbackQrSvg(message: string): string {
  const safeMsg = escapeXmlText(message.slice(0, 44));
  return [
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 180 180" role="img" aria-label="Offline QR unavailable">',
    '<rect width="180" height="180" rx="8" fill="#0F161E" stroke="#334155" stroke-width="2"/>',
    '<text x="90" y="82" text-anchor="middle" fill="#F1F5F9" font-family="monospace" font-size="11" font-weight="700">QR UNAVAILABLE</text>',
    `<text x="90" y="102" text-anchor="middle" fill="#94A3B8" font-family="monospace" font-size="8.5">${safeMsg}</text>`,
    "</svg>",
  ].join("");
}

/**
 * Renders a standards-compliant scannable QR code SVG string entirely in the browser
 * with zero network calls.
 */
export async function renderOfflineQrSvg(
  text: string,
  options?: OfflineQrOptions
): Promise<string> {
  if (!text || text.length === 0) {
    return buildFallbackQrSvg("Empty payload");
  }

  try {
    const svg = await QRCode.toString(text, {
      type: "svg",
      errorCorrectionLevel: options?.errorCorrectionLevel ?? "M",
      margin: options?.margin ?? 1,
      color: {
        dark: options?.darkColor ?? "#0B1218",
        light: options?.lightColor ?? "#FFFFFF",
      },
    });
    if (typeof svg === "string" && svg.trim().startsWith("<svg")) {
      return svg;
    }
    return buildFallbackQrSvg("Unexpected QR SVG output");
  } catch (err) {
    const reason = err instanceof Error ? err.message : "Encode failed";
    return buildFallbackQrSvg(reason);
  }
}
