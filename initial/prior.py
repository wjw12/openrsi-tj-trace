"""Compare the independent physical results with the earlier rounded table."""
from report import read
p=[.2326996975,.2178006694,.2048790757,.1929854108,.1830757869,.1756187126,.1705590611,
   .1676023417,.1663967831,.1666122485,.1679636016,.1702106130,.1731506722,.1766112145,.1804440545]
r={t['J']:t['C'] for t in read(18,'') if not t['mod']}
g={t['J']:t['C'] for t in read(18,'cpu')}
print('independent physical grid against #3620 rounded table',len(r),'max |difference|',max(abs(r[j]-g[j]-x) for j,x in zip(sorted(r),p)))
