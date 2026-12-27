"use strict";
// Draws hands from their 21 points, one colour per finger (see .bones in style.css).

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
