/* Declarative 2D singing-head skin registry and Cozy Christmas default skin. */

export const DEFAULT_SKIN_ID = "cozy_christmas";

const SKIN_REGISTRY = new Map();

function clamp(v, lo, hi) {
  return v < lo ? lo : v > hi ? hi : v;
}

function lerp(a, b, t) {
  return a + (b - a) * t;
}

export function registerHeadSkin(skin) {
  if (!skin || !skin.id) {
    throw new Error("Head skin must define an id");
  }
  SKIN_REGISTRY.set(skin.id, skin);
  return skin;
}

export function getHeadSkin(id = DEFAULT_SKIN_ID) {
  return SKIN_REGISTRY.get(id) || SKIN_REGISTRY.get(DEFAULT_SKIN_ID);
}

export function listHeadSkins() {
  return Array.from(SKIN_REGISTRY.values()).map((s) => ({
    id: s.id,
    name: s.name,
    description: s.description || "",
  }));
}

export function resolveHeadPalette(skin = getHeadSkin()) {
  const styles = getComputedStyle(document.documentElement);
  const read = (cssVar, fallback) => styles.getPropertyValue(cssVar).trim() || fallback;
  const spec = (skin && skin.paletteTokens) || {};
  const out = {};
  for (const [key, [cssVar, fallback]] of Object.entries(spec)) {
    out[key] = read(cssVar, fallback);
  }
  return out;
}

function traceLipChain(ctx, pts, { moveFirst = false } = {}) {
  if (!pts.length) {
    return;
  }
  if (moveFirst) {
    ctx.moveTo(pts[0].x, pts[0].y);
  } else {
    ctx.lineTo(pts[0].x, pts[0].y);
  }
  for (let i = 1; i < pts.length; i += 1) {
    ctx.lineTo(pts[i].x, pts[i].y);
  }
}

function traceUpperProfile(ctx, g, lm, k) {
  ctx.moveTo(lm.backNeckX, g.safeNeckBotY);
  ctx.lineTo(lm.backNeckX, 0.8 * k);
  ctx.bezierCurveTo(lm.backNeckX - 0.6 * k, 3.2 * k, -7.2 * k, 6.2 * k, -7.1 * k, 11.4 * k);
  ctx.bezierCurveTo(-7.0 * k, 16.6 * k, -3.8 * k, g.craniumTopY, 0.8 * k, g.craniumTopY);
  ctx.bezierCurveTo(4.5 * k, g.craniumTopY - 0.2 * k, g.browX + 0.15 * k, 16.8 * k, g.browX, g.browY);
  ctx.quadraticCurveTo(g.noseBridgeX, g.noseBridgeY, g.noseTipX, g.noseTipY + 0.22 * k);
  ctx.bezierCurveTo(
    g.noseTipX + 0.22 * k,
    g.noseTipY - 0.08 * k,
    g.noseTipX + 0.12 * k,
    lm.subnasale.y - 0.08 * k,
    lm.subnasale.x,
    lm.subnasale.y
  );
  traceLipChain(ctx, lm.upperLipOuter, { moveFirst: false });
}

function traceLowerProfile(ctx, g, lm, k, { moveFirst = false } = {}) {
  if (moveFirst) {
    ctx.moveTo(lm.llTip.x, lm.llTip.y);
  } else {
    ctx.lineTo(lm.llTip.x, lm.llTip.y);
  }
  ctx.bezierCurveTo(
    lm.llTip.x - 0.25 * k,
    lerp(lm.llTip.y, g.safeChinY, 0.35),
    g.safeChinX + 0.35 * k,
    lerp(lm.llTip.y, g.safeChinY, 0.72),
    g.safeChinX,
    g.safeChinY
  );
  ctx.bezierCurveTo(
    g.safeChinX - 0.25 * k,
    g.safeChinY - 0.75 * k,
    lerp(g.safeChinX, lm.underChin.x, 0.55),
    g.safeUnderY - 0.25 * k,
    lm.underChin.x,
    g.safeUnderY
  );
  ctx.bezierCurveTo(
    lerp(lm.underChin.x, lm.frontNeckX, 0.55),
    g.safeUnderY + 0.05 * k,
    lm.frontNeckX,
    g.throatY + 0.9 * k,
    lm.frontNeckX,
    g.throatY
  );
  ctx.lineTo(lm.frontNeckX, g.safeNeckBotY);
}

const COZY_CHRISTMAS_SKIN = {
  id: "cozy_christmas",
  name: "Cozy Christmas Knit",
  description: "Warm striped knit beanie, sage scarf with fringes, and clean storybook profile.",
  boundsCm: { minX: -11.2, maxX: 10.6, minY: -6.8, maxY: 23.0 },
  paletteTokens: {
    stageBg: ["--head-stage-bg", "#fbfaf7"],
    stageGlow: ["--head-stage-glow", "rgba(47, 93, 80, 0.08)"],
    headFill: ["--head-fill", "#e3dfd4"],
    headFillAlt: ["--head-fill-alt", "#d6d0c2"],
    headStroke: ["--head-stroke", "#34332e"],
    cavity: ["--head-cavity", "#fbfaf7"],
    cavityTint: ["--head-cavity-tint", "#e8efec"],
    airway: ["--head-airway", "#2f5d50"],
    tongue: ["--head-tongue", "#d98d73"],
    tongueStroke: ["--head-tongue-stroke", "#7d3e28"],
    velum: ["--head-velum", "#cfa193"],
    glottis: ["--head-glottis", "#b55433"],
    tooth: ["--head-tooth", "#fbfaf7"],
    blush: ["--head-blush", "rgba(217, 128, 102, 0.34)"],
    knitRed: ["--head-knit-red", "#a94438"],
    knitCream: ["--head-knit-cream", "#f4efe6"],
    scarfGreen: ["--head-scarf-green", "#4f7565"],
    scarfTrim: ["--head-scarf-trim", "#628b79"],
    hair: ["--head-hair", "#6a4c3b"],
    accent: ["--accent", "#2f5d50"],
    warm: ["--warm", "#9e4f33"],
    ink: ["--ink", "#1d1d1b"],
    muted: ["--muted", "#5c5a53"],
    hudBg: ["--head-hud-bg", "rgba(246, 245, 241, 0.9)"],
    hudBorder: ["--head-hud-border", "rgba(52, 51, 46, 0.18)"],
  },

  resolveMorph(body, options = {}) {
    // Derive subtle proportions strictly from physical tract scale; visual styling is independent.
    const scale = clamp(Number(body.scale) || 1.0, 0.7, 1.05);
    const compact = clamp((1.0 - scale) / 0.28, 0, 1);
    const child = clamp(Number(body.child) || 0, 0, 1);
    return {
      compact,
      child,
      longHairStyle: options && options.longHair ? 1 : 0,
      jawSoftness: compact * 0.55 + child * 0.45,
      noseScale: lerp(1.0, 0.82, compact) * lerp(1.0, 0.78, child),
      cheekRoundness: 1.0 + child * 0.22 + compact * 0.08,
      craniumLift: child * 0.35,
    };
  },

  drawBack() {
    // Hair renders in drawHairOver so it naturally overlaps the back skull behind the ear.
  },

  drawHairOver(ctx, env) {
    const { k, morph, palette, anim } = env;
    if (morph.longHairStyle <= 0.05) {
      return;
    }

    const h = morph.longHairStyle;
    const sway = anim.swayX * 0.5;
    const outX = lerp(0.55, 1.75, h) * k;

    ctx.save();
    ctx.globalAlpha = Math.min(1, h * 1.8);
    ctx.fillStyle = palette.hair;
    ctx.strokeStyle = palette.headStroke;
    ctx.lineWidth = 0.28 * k;
    ctx.lineJoin = "round";
    ctx.lineCap = "round";

    // Flowing hair mass overlapping the back skull behind the ear, tucked under cuff and scarf.
    ctx.beginPath();
    ctx.moveTo(-6.95 * k, 13.05 * k);
    ctx.bezierCurveTo(
      -7.55 * k - outX * 0.85,
      8.4 * k,
      -6.6 * k - outX * 0.72 + sway * 0.35,
      2.9 * k,
      -5.25 * k - outX * 0.35 + sway * 0.5,
      -1.2 * k
    );
    ctx.quadraticCurveTo(-4.75 * k + sway * 0.25, -1.55 * k, -4.05 * k, -1.5 * k);
    ctx.bezierCurveTo(-4.3 * k, 1.4 * k, -4.9 * k, 5.2 * k, -5.12 * k, 8.6 * k);
    ctx.bezierCurveTo(-5.28 * k, 10.6 * k, -5.45 * k, 12.1 * k, -5.58 * k, 13.45 * k);
    ctx.closePath();
    ctx.fill();
    ctx.stroke();

    // Subtle inner strand line matching the overlapping back-hair sweep.
    ctx.globalAlpha *= 0.4;
    ctx.lineWidth = 0.16 * k;
    ctx.beginPath();
    ctx.moveTo(-6.25 * k, 12.3 * k);
    ctx.bezierCurveTo(
      -6.65 * k - outX * 0.45,
      8.0 * k,
      -5.95 * k - outX * 0.38 + sway * 0.25,
      3.0 * k,
      -4.75 * k - outX * 0.12 + sway * 0.35,
      -0.85 * k
    );
    ctx.stroke();
    ctx.restore();
  },

  drawHeadBase(ctx, env) {
    const { k, lm, morph, palette } = env;
    const ns = morph.noseScale;
    const craniumTopY = (19.0 + morph.craniumLift) * k;
    const browX = (6.35 - 0.15 * morph.child) * k;
    const browY = (13.95 + morph.craniumLift * 0.35) * k;
    const noseTipX = lm.subnasale.x + (1.32 * ns) * k;
    const noseTipY = lm.subnasale.y + (0.62 + 0.12 * morph.compact) * k;

    // Clamp lower profile coordinates into one smooth rounded chin and jaw curve.
    const safeNeckBotY = lm.neckBotY;
    const safeChinX = Math.min(lm.llTip.x - 0.15 * k, Math.max(lm.chin.x + 0.25 * k, lm.mentolabial.x - 0.05 * k)) - morph.jawSoftness * 0.22 * k;
    const safeChinY = Math.max(safeNeckBotY + 1.7 * k, lm.chin.y + 0.1 * k);
    const safeUnderY = Math.max(safeNeckBotY + 1.15 * k, Math.min(safeChinY - 0.45 * k, lm.underChin.y - 0.15 * k));
    const throatY = Math.max(safeNeckBotY + 0.9 * k, Math.min(safeUnderY - 0.35 * k, 1.35 * k));

    const g = {
      craniumTopY,
      browX,
      browY,
      noseTipX,
      noseTipY,
      noseBridgeX: lerp(browX, noseTipX, 0.42),
      noseBridgeY: lerp(browY, noseTipY, 0.62),
      safeNeckBotY,
      safeChinX,
      safeChinY,
      safeUnderY,
      throatY,
    };

    ctx.save();
    ctx.fillStyle = palette.headFill;
    ctx.beginPath();
    traceUpperProfile(ctx, g, lm, k);
    traceLowerProfile(ctx, g, lm, k, { moveFirst: false });
    ctx.closePath();
    ctx.fill();
    ctx.restore();

    return {
      upperStroke: (targetCtx) => {
        targetCtx.beginPath();
        traceUpperProfile(targetCtx, g, lm, k);
        targetCtx.stroke();
      },
      lowerStroke: (targetCtx) => {
        targetCtx.beginPath();
        traceLowerProfile(targetCtx, g, lm, k, { moveFirst: true });
        targetCtx.stroke();
      },
      noseTipX,
      noseTipY,
      browX,
      browY,
      craniumTopY,
    };
  },

  drawFace(ctx, env) {
    const { k, morph, palette, anim, frame } = env;
    const voicing = clamp(Number(frame.voicing) || 0, 0, 1);
    const rms = clamp(Number(frame.out_rms) || 0, 0, 1);
    const singEnergy = voicing * Math.min(1, rms * 3.0);

    // Friendly round side ear anchored near TMJ.
    const earX = -3.35 * k;
    const earY = 10.65 * k;
    ctx.save();
    ctx.fillStyle = palette.headFillAlt;
    ctx.strokeStyle = palette.headStroke;
    ctx.lineWidth = 0.28 * k;
    ctx.lineCap = "round";
    ctx.beginPath();
    ctx.ellipse(earX, earY, 1.05 * k, 1.48 * k, 0.14, Math.PI * 0.35, Math.PI * 1.65);
    ctx.fill();
    ctx.stroke();

    ctx.lineWidth = 0.2 * k;
    ctx.beginPath();
    ctx.arc(earX + 0.08 * k, earY - 0.05 * k, 0.52 * k, Math.PI * 0.62, Math.PI * 1.42);
    ctx.stroke();

    // Soft warm rosy cheek blush boosted gently while singing.
    ctx.save();
    ctx.globalAlpha = 0.68 + singEnergy * 0.28;
    ctx.fillStyle = palette.blush;
    ctx.beginPath();
    ctx.ellipse(3.85 * k, 11.0 * k, 1.05 * morph.cheekRoundness * k, 0.62 * morph.cheekRoundness * k, -0.08, 0, Math.PI * 2);
    ctx.fill();
    ctx.restore();

    // Expressive eye with clean breathing room below the beanie cuff.
    const eyeX = 4.55 * k;
    const eyeY = (12.6 + morph.craniumLift * 0.15) * k;
    const blink = clamp(anim.blink || 0, 0, 1);
    const squint = clamp(anim.squint || 0, 0, 1);
    const eyeRx = 0.52 * k;
    const eyeRy = Math.max(0.08 * k, 0.56 * k * (1 - blink * 0.92) * (1 - squint * 0.25));

    ctx.fillStyle = palette.headStroke;
    ctx.strokeStyle = palette.headStroke;
    if (blink > 0.78) {
      ctx.lineWidth = 0.28 * k;
      ctx.beginPath();
      ctx.moveTo(eyeX - eyeRx * 1.05, eyeY);
      ctx.quadraticCurveTo(eyeX, eyeY - 0.22 * k, eyeX + eyeRx * 1.05, eyeY + 0.04 * k);
      ctx.stroke();
    } else {
      ctx.beginPath();
      ctx.ellipse(eyeX, eyeY, eyeRx, eyeRy, 0, 0, Math.PI * 2);
      ctx.fill();
      if (blink < 0.35) {
        ctx.fillStyle = palette.knitCream;
        ctx.beginPath();
        ctx.arc(eyeX + 0.16 * k, eyeY + 0.18 * k, 0.15 * k, 0, Math.PI * 2);
        ctx.fill();
      }
    }

    // Soft upper-lid curve and two tiny gentle lashes when Hair & Lashes is enabled.
    if (morph.longHairStyle > 0.05 && blink < 0.78) {
      ctx.save();
      ctx.globalAlpha = morph.longHairStyle * (1 - blink * 0.65);
      ctx.strokeStyle = palette.headStroke;
      ctx.lineWidth = 0.16 * k;
      ctx.lineCap = "round";
      ctx.beginPath();
      ctx.ellipse(eyeX, eyeY + 0.04 * k, eyeRx * 1.06, eyeRy * 1.04, 0, Math.PI * 0.12, Math.PI * 0.88);
      ctx.stroke();
      ctx.lineWidth = 0.14 * k;
      ctx.beginPath();
      ctx.moveTo(eyeX + eyeRx * 0.82, eyeY + eyeRy * 0.36);
      ctx.quadraticCurveTo(eyeX + eyeRx * 1.15, eyeY + eyeRy * 0.44, eyeX + eyeRx * 1.28, eyeY + eyeRy * 0.62);
      ctx.moveTo(eyeX + eyeRx * 0.56, eyeY + eyeRy * 0.78);
      ctx.quadraticCurveTo(eyeX + eyeRx * 0.82, eyeY + eyeRy * 0.96, eyeX + eyeRx * 0.9, eyeY + eyeRy * 1.16);
      ctx.stroke();
      ctx.restore();
    }

    // Friendly softly arched eyebrow kept open and lifted at the front end.
    const browLift = (anim.browLift || 0) * k;
    ctx.strokeStyle = palette.headStroke;
    ctx.lineWidth = lerp(0.28, 0.22, morph.longHairStyle) * k;
    ctx.beginPath();
    ctx.moveTo(eyeX - 0.92 * k, eyeY + 1.16 * k + browLift * 0.5);
    ctx.quadraticCurveTo(eyeX + 0.05 * k, eyeY + 1.58 * k + browLift, eyeX + 0.88 * k, eyeY + 1.32 * k + browLift * 0.8);
    ctx.stroke();
    ctx.restore();
  },

  drawAccessoryTop(ctx, env) {
    const { k, morph, palette, anim } = env;
    const lift = morph.craniumLift * k;
    const swayX = anim.swayX || 0;
    const swayY = anim.swayY || 0;

    ctx.save();
    ctx.lineJoin = "round";
    ctx.lineCap = "round";

    const domePath = () => {
      ctx.beginPath();
      ctx.moveTo(-7.25 * k, 13.0 * k + lift);
      ctx.bezierCurveTo(-7.45 * k, 18.2 * k + lift, -3.9 * k, 20.9 * k + lift, 0.5 * k, 20.8 * k + lift);
      ctx.bezierCurveTo(4.2 * k, 20.7 * k + lift, 6.1 * k, 18.4 * k + lift, 6.15 * k, 15.2 * k + lift);
      ctx.quadraticCurveTo(-0.5 * k, 16.25 * k + lift, -7.25 * k, 13.0 * k + lift);
      ctx.closePath();
    };

    domePath();
    ctx.fillStyle = palette.knitRed;
    ctx.fill();

    // Clean cream festive stripe clipped inside the beanie dome.
    ctx.save();
    domePath();
    ctx.clip();
    ctx.fillStyle = palette.knitCream;
    ctx.strokeStyle = palette.headStroke;
    ctx.lineWidth = 0.2 * k;
    // Extend the bottom of the cream stripe behind the green cuff so zero red sliver peeks through.
    ctx.beginPath();
    ctx.moveTo(-7.8 * k, 15.35 * k + lift);
    ctx.quadraticCurveTo(-0.4 * k, 18.6 * k + lift, 6.9 * k, 17.5 * k + lift);
    ctx.lineTo(6.9 * k, 14.4 * k + lift);
    ctx.quadraticCurveTo(-0.4 * k, 15.2 * k + lift, -7.8 * k, 12.2 * k + lift);
    ctx.closePath();
    ctx.fill();
    ctx.stroke();
    ctx.restore();

    domePath();
    ctx.strokeStyle = palette.headStroke;
    ctx.lineWidth = 0.3 * k;
    ctx.stroke();

    // Cream pom-pom anchored firmly on top with subtle backward-leaning sway.
    ctx.fillStyle = palette.knitCream;
    ctx.beginPath();
    ctx.arc(-1.65 * k + swayX, 21.12 * k + lift + swayY * 0.35, 1.38 * k, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();

    // Thick folded sage-pine cuff with subtle knit rib lines.
    const c0 = { x: -7.55 * k, y: 12.15 * k + lift };
    const c1 = { x: -0.7 * k, y: 15.65 * k + lift };
    const c2 = { x: 6.45 * k, y: 14.95 * k + lift };
    const c3 = { x: 6.35 * k, y: 16.55 * k + lift };
    ctx.fillStyle = palette.scarfGreen;
    ctx.beginPath();
    ctx.moveTo(c0.x, c0.y);
    ctx.quadraticCurveTo(c1.x, c1.y - 0.1 * k, c2.x, c2.y);
    ctx.quadraticCurveTo(c2.x + 0.52 * k, lerp(c2.y, c3.y, 0.5), c3.x, c3.y);
    ctx.quadraticCurveTo(c1.x, c1.y + 1.55 * k, -7.25 * k, 13.75 * k + lift);
    ctx.quadraticCurveTo(-7.95 * k, 12.95 * k + lift, c0.x, c0.y);
    ctx.closePath();
    ctx.fill();
    ctx.stroke();

    ctx.lineWidth = 0.18 * k;
    ctx.globalAlpha = 0.42;
    for (const u of [0.16, 0.33, 0.5, 0.67, 0.84]) {
      const arch = 4 * u * (1 - u) * 1.05 * k;
      ctx.beginPath();
      ctx.moveTo(lerp(-7.05 * k, 6.15 * k, u), lerp(13.75 * k, 16.5 * k, u) + arch + lift - 0.18 * k);
      ctx.lineTo(lerp(-7.35 * k, 6.25 * k, u), lerp(12.2 * k, 14.95 * k, u) + arch + lift + 0.18 * k);
      ctx.stroke();
    }
    ctx.globalAlpha = 1;
    ctx.restore();
  },

  drawAccessoryNeck(ctx, env) {
    const { k, lm, palette, anim } = env;
    const sway = (anim.swayX || 0) * 0.8;

    // Position scarf cleanly below the glottis (~0.16..0.94 cm) hugging the shorter neck base.
    const topY = -1.15 * k;
    const botY = -3.2 * k;
    const leftX = lm.backNeckX - 0.95 * k;
    const rightX = lm.frontNeckX + 0.95 * k;
    const tailTopX = rightX - 1.55 * k;
    const tailBotX = rightX - 0.9 * k + sway;
    const tailTopY = topY - 0.65 * k;
    const tailBotY = -5.15 * k;
    const tailW = 1.65 * k;

    const tailPath = () => {
      ctx.beginPath();
      ctx.moveTo(tailTopX - tailW * 0.48, tailTopY);
      ctx.quadraticCurveTo(tailTopX - tailW * 0.4 + sway * 0.45, lerp(tailTopY, tailBotY, 0.52), tailBotX - tailW * 0.55, tailBotY);
      ctx.lineTo(tailBotX + tailW * 0.55, tailBotY);
      ctx.quadraticCurveTo(tailTopX + tailW * 0.5 + sway * 0.45, lerp(tailTopY, tailBotY, 0.52), tailTopX + tailW * 0.48, tailTopY);
      ctx.closePath();
    };

    ctx.save();
    ctx.lineJoin = "round";
    ctx.lineCap = "round";

    tailPath();
    ctx.fillStyle = palette.scarfGreen;
    ctx.fill();

    // Clip holiday stripes inside the tail path so they never overhang during sway.
    ctx.save();
    tailPath();
    ctx.clip();
    const stripeY = lerp(tailTopY, tailBotY, 0.74);
    ctx.fillStyle = palette.knitCream;
    ctx.fillRect(tailTopX - tailW * 2, stripeY - 0.32 * k, tailW * 4, 0.52 * k);
    ctx.fillStyle = palette.knitRed;
    ctx.fillRect(tailTopX - tailW * 2, stripeY + 0.22 * k, tailW * 4, 0.28 * k);
    ctx.restore();

    tailPath();
    ctx.strokeStyle = palette.headStroke;
    ctx.lineWidth = 0.28 * k;
    ctx.stroke();

    // Draw dark outline under bright white fringes so they stay crisp in both themes.
    const drawFringes = () => {
      for (let i = 0; i < 5; i += 1) {
        const u = i / 4;
        const fx = lerp(tailBotX - tailW * 0.46, tailBotX + tailW * 0.46, u);
        const flare = (u - 0.5) * 0.28 * k + sway * 0.35;
        ctx.beginPath();
        ctx.moveTo(fx, tailBotY - 0.05 * k);
        ctx.quadraticCurveTo(fx + flare * 0.4, tailBotY - 0.48 * k, fx + flare, tailBotY - 0.92 * k);
        ctx.stroke();
      }
    };
    ctx.save();
    ctx.strokeStyle = palette.headStroke;
    ctx.lineWidth = 0.38 * k;
    ctx.globalAlpha = 0.55;
    drawFringes();
    ctx.restore();
    ctx.strokeStyle = palette.knitCream;
    ctx.lineWidth = 0.24 * k;
    drawFringes();

    // Wrapped winter scarf collar around the lower neck.
    const collarPath = () => {
      ctx.beginPath();
      ctx.moveTo(leftX + 0.85 * k, topY);
      ctx.quadraticCurveTo(lerp(leftX, rightX, 0.5), topY - 0.35 * k, rightX - 0.75 * k, topY);
      ctx.quadraticCurveTo(rightX + 0.25 * k, lerp(topY, botY, 0.5), rightX - 0.75 * k, botY);
      ctx.quadraticCurveTo(lerp(leftX, rightX, 0.5), botY - 0.38 * k, leftX + 0.85 * k, botY);
      ctx.quadraticCurveTo(leftX - 0.25 * k, lerp(topY, botY, 0.5), leftX + 0.85 * k, topY);
      ctx.closePath();
    };

    collarPath();
    ctx.fillStyle = palette.scarfGreen;
    ctx.fill();

    ctx.save();
    collarPath();
    ctx.clip();
    ctx.fillStyle = palette.knitCream;
    ctx.fillRect(leftX + 0.9 * k, botY - 0.2 * k, 0.75 * k, topY - botY + 0.4 * k);
    ctx.fillStyle = palette.knitRed;
    ctx.fillRect(leftX + 1.72 * k, botY - 0.2 * k, 0.38 * k, topY - botY + 0.4 * k);
    ctx.restore();

    collarPath();
    ctx.strokeStyle = palette.headStroke;
    ctx.lineWidth = 0.28 * k;
    ctx.stroke();

    ctx.fillStyle = palette.scarfTrim;
    ctx.beginPath();
    ctx.ellipse(rightX - 1.55 * k, lerp(topY, botY, 0.58), 0.95 * k, 0.82 * k, -0.18, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();
    ctx.restore();
  },
};

registerHeadSkin(COZY_CHRISTMAS_SKIN);
