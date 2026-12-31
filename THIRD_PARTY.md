# Third-party material

## Station connections and starting stations

`board/connections.txt` and the starting stations in `board/__init__.py` are derived from
https://github.com/inejc/scotland-yard (`board_file.xml` and `PlayersOnBoard.java`).
Changes: reformatted, and taxi links 99-112 and 159-198 added.

The MIT License (MIT)

Copyright (c) 2015 Nejc Ilenič

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.



## Map layout and artwork

`board/layout.txt` is an original arrangement. Each station was first assigned to a coarse
zone of an 8 by 6 grid, using station coordinates in
https://github.com/AlexElvers/scotland-yard-data as a guide, so that stations stay in a
familiar part of the city. Their exact places were then computed to space them evenly and
stop taxi lines crossing. No coordinates or artwork were copied.

`viewer/static/map.webp` was made for this project with Google Gemini, from a street plan drawn
from `board/layout.txt` and `board/connections.txt`. The lines and markers are drawn by the page.
