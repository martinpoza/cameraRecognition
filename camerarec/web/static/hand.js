"use strict";
// Draws hands from their 21 points, one shade per finger (see .bones in style.css).

const FINGERS = [[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12], [13, 14, 15, 16], [17, 18, 19, 20]];
const PALM = [0, 1, 5, 9, 13, 17, 0];
const SVG = "http://www.w3.org/2000/svg";

function drawHand(points, className = "") {
  const group = document.createElementNS(SVG, "g");
  group.setAttribute("class", `bones ${className}`);
  const line = (indexes, name) => {
    const path = document.createElementNS(SVG, "path");
    path.setAttribute("class", name);
    path.setAttribute("d", `M${indexes.map((i) => points[i].join(" ")).join("L")}`);
    group.append(path);
  };
  FINGERS.forEach((finger) => line(finger, "halo"));
  line(PALM, "palm");
  FINGERS.forEach((finger, n) => line(finger, `f${n}`));
  for (const [x, y] of points) {
    const joint = document.createElementNS(SVG, "circle");
    joint.setAttribute("cx", x);
    joint.setAttribute("cy", y);
    group.append(joint);
  }
  return group;
}

// A movement: the hand it starts with, faint, its path, and the hand it ends with.
function movementPortrait({ path, first, points }) {
  const svg = document.createElementNS(SVG, "svg");
  svg.setAttribute("aria-hidden", "true");
  const place = path.map(([x, y]) => [x * 2.6, y * 2.6]);
  const hand = (shape, [x, y], name) => {
    const drawing = drawHand(shape, name);
    drawing.setAttribute("transform", `translate(${x} ${y}) scale(.62)`);
    return drawing;
  };
  svg.append(hand(first, place[0], "ghost"));
  for (let n = 1; n < place.length; n++) {
    const line = document.createElementNS(SVG, "path");
    line.setAttribute("class", "trail");
    line.setAttribute("d", `M${place[n - 1].join(" ")}L${place[n].join(" ")}`);
    line.setAttribute("stroke-width", (0.2 * n) / place.length);
    svg.append(line);
  }
  svg.append(hand(points, place[place.length - 1]));
  const middle = (axis) => {
    const values = place.map((p) => p[axis]);
    return (Math.min(...values) + Math.max(...values)) / 2;
  };
  svg.setAttribute("viewBox", `${middle(0) - 2.4} ${middle(1) - 2.4} 4.8 4.8`);
  return svg;
}

// A still portrait, centred in a square.
function portrait(points) {
  const svg = document.createElementNS(SVG, "svg");
  const middle = (axis) => {
    const values = points.map((p) => p[axis]);
    return (Math.min(...values) + Math.max(...values)) / 2;
  };
  svg.setAttribute("viewBox", `${middle(0) - 2} ${middle(1) - 2} 4 4`);
  svg.setAttribute("aria-hidden", "true");
  svg.append(drawHand(points));
  return svg;
}
