export function toggleFilteredSelection(selected:Set<string>,filteredIds:string[]):Set<string>{
 const next=new Set(selected),all=filteredIds.length>0&&filteredIds.every(id=>selected.has(id));
 filteredIds.forEach(id=>all?next.delete(id):next.add(id));
 return next;
}
