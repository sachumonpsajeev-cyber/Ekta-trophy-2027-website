# Ekta Volleyball Trophy 2027 – Tournament Website

A responsive website for an international community volleyball tournament, built with plain HTML, CSS and JavaScript (no frameworks, single file).

**Live site:** https://sachumonpsajeev-cyber.github.io/Ekta-trophy-2027-website/

## Features
- **Tournament bracket** drawn as SVG: two round-robin groups feed the semi-finals, the 3rd / 4th place match and the final
- **Round-robin tables** for Group A and Group B with points and set scores
- **Match-day schedule** on a single court (30-minute group matches, 45-minute knockout matches)
- **Statistics** leaderboards (points, attack points, blocks, aces per game) and **player profiles** with match logs
- **Team rosters**, sponsors, contacts and a Rules popup
- **Apply page** with a downloadable Excel application sheet for teams from any country: team details, up to 12 players, nationality and representing country drop-down lists, club and contact details
- Dark and light theme support, mobile-friendly navigation

## Tech
HTML5, CSS3 (custom properties, grid, flexbox), vanilla JavaScript (DOM building, SVG generation, hash-based routing). Hosted on GitHub Pages.

## Files
```
index.html                               the whole website
Ekta_Trophy_2027_Team_Application.xlsx   team application sheet (download from the Apply page)
README.md                                this file
```

## Run locally
Download or clone the repository and open `index.html` in a browser, or use the Live Server extension in VS Code.

## Notes
- Teams, results, schedule and players shown are **dummy data** for layout purposes until the real entries are confirmed.
- Applications are sent by email: players download the Excel sheet, fill it in and email it to the organisers.

## What I learned
- Building a multi-view site without a framework
- Generating SVG graphics from data
- Responsive layouts and theming with CSS variables
- Publishing with Git and GitHub Pages