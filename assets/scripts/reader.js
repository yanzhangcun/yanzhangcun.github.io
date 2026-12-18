const progress = document.getElementById("progress");
function updateProgress(){
  const length = document.documentElement.scrollHeight-window.innerHeight;
  progress.style.transform = "scaleX("+(length>0 ? Math.min(1,window.scrollY/length) : 1)+")";
}
addEventListener("scroll",updateProgress,{passive:true});
addEventListener("resize",updateProgress);
addEventListener("load",updateProgress);
updateProgress();

// The size experiment accompanies the detection note.
const grid = document.getElementById("yolo-grids");
if(grid){
  const table = grid.querySelector("table");
  const controls = document.createElement("div");
  controls.innerHTML = '<label>输入边长 <input type="range" min="320" max="1280" step="32" value="640"></label><button type="button">恢复 640</button>';
  grid.prepend(controls);
  const size = controls.querySelector("input");
  function updateGrid(){
    table.caption.querySelector("span").textContent = size.value;
    let total=0;
    for(const row of table.tBodies[0].rows){
      const side=size.valueAsNumber/Number(row.cells[1].textContent);
      row.cells[2].textContent = side+" × "+side;
      row.cells[3].textContent = side*side;
      total+=side*side;
    }
    table.tFoot.querySelector("td").textContent=total;
    size.setAttribute("aria-valuetext",size.value+" 像素，"+total+" 个候选位置");
  }
  size.addEventListener("input",updateGrid);
  controls.querySelector("button").addEventListener("click",()=>{size.value="640";updateGrid()});
  updateGrid();
}
