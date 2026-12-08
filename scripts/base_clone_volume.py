"""Orthographic VTK cutaways for both mock and real volume plates."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize


def fields(rng, count):
    x,y,z=np.meshgrid(np.linspace(0,1,36),np.linspace(0,1,36),np.linspace(0,1,14),indexing="ij")
    output=[]
    for i in range(count):
        centers=rng.uniform(.25,.75,(1+i%4,2))
        r2=np.min([(x-a)**2+(y-b)**2 for a,b in centers],axis=0)
        k=6+48*(.5+.48*np.sin(x*5+y*2+i)*np.cos(y*6-z*2)+.015*np.sin(z*9))
        temp=[]; pressure=[]; err=[]
        for year in (10,20):
            cold=np.exp(-r2/(.016+.0015*year))*(.67+.33*z)
            temp.append(159-139*cold)
            pressure.append(13+9*(1-z)+8*np.exp(-r2/.0015))
            err.append(np.sin(12*x+4*y)*np.exp(-r2/.034)*2.8)
        output.append(dict(k=k,phi=.03+.055*k/k.max(),temp=np.asarray(temp),
                           pressure=np.asarray(pressure),error=np.asarray(err),wells=centers))
    return output


PALETTE = LinearSegmentedColormap.from_list(
    "blue_ivory_red",
    [(0.0, "#1d4e89"), (0.28, "#6ca8cc"), (0.50, "#f4f1ea"), (0.76, "#e8a587"), (1.0, "#b83b36")],
    N=257,
)


class Renderer:
    def __init__(self, *, elongated=False, cmap=None):
        self.elongated = elongated
        self.cmap = cmap or (PALETTE if elongated else "viridis")
        import pyvista as pv
        self.pv=pv
        self.plotter=pv.Plotter(off_screen=True,window_size=(590,460) if elongated else (360,360),lighting=None)
        self.plotter.set_background("white")
        self.plotter.enable_anti_aliasing("msaa",multi_samples=4)

    def render(self,volume,limits,wells,*,error=False):
        pv=self.pv
        lx,ly,lz = (1.42,1,.42) if self.elongated else (1,1,.46)
        cx,cy,cz = (.90,.48,.21) if self.elongated else (.5,.5,.23)
        x,y,z=np.meshgrid(np.linspace(0,lx,volume.shape[0]),np.linspace(0,ly,volume.shape[1]),
                          np.linspace(0,lz,volume.shape[2]),indexing="ij")
        model=pv.StructuredGrid(x,y,z)
        model.point_data["value"]=volume.ravel(order="F")
        a,b,c=model.cell_centers().points.T
        mesh=model.extract_cells((a>=cx)|(b>=cy)|(c<cz)).extract_surface(algorithm="dataset_surface")
        p=self.plotter
        p.clear()
        p.add_mesh(mesh,scalars="value",clim=limits,cmap=self.cmap,lighting=False,show_scalar_bar=False)
        # Align the wireframe with the actual retained grid faces.
        cx,cy,cz = (axis[np.searchsorted((axis[:-1]+axis[1:])/2,v)]
                    for axis,v in ((x[:,0,0],cx),(y[0,:,0],cy),(z[0,0,:],cz)))
        rim=np.array([(0,0),(lx,0),(lx,ly),(0,ly),(0,0)])
        cut=np.array([(0,cy),(cx,cy),(cx,0)])
        edge = "#1e293b" if self.elongated else "white"
        width = 1.65 if error else 1.2 if self.elongated else 2.1
        for xy,height in ((rim,lz+.003),(rim,0),(cut,lz+.003),(cut,cz+.003)):
            p.add_lines(np.c_[xy,np.full(len(xy),height)],color=edge,width=width,connected=True)
        for i,j in cut:
            p.add_lines(np.array([[i,j,cz],[i,j,lz+.003]]),color=edge,width=width)
        for i,j in rim[:-1]:
            p.add_lines(np.array([[i,j,0],[i,j,lz+.003]]),color=edge,width=width)
        for i,well in enumerate(wells):
            a,b = well[:2]
            ring = well[2] if len(well)>2 else i>0
            a,b = a*lx,b*ly
            level=(cz if a<cx and b<cy else lz)+.007
            p.add_mesh(pv.Disc(center=(a,b,level),inner=.019 if ring else 0,outer=.044),
                       color="#1e293b",lighting=False)
            p.add_mesh(pv.Disc(center=(a,b,level+.002),inner=.022 if ring else 0,outer=.035),
                       color="white",lighting=False)
        p.camera_position=[(-2.65,-2.95,2.50),(lx*.5,ly*.5,lz*.45),(0,0,1)] if self.elongated else [
            (-2.7,-2.7,2.87),(.5,.5,.21),(0,0,1)]
        p.enable_parallel_projection()
        p.camera.parallel_scale=.92
        p.render()
        rgba=p.screenshot(transparent_background=True,return_img=True)
        region=np.argwhere(rgba[...,3]>0)
        low=region.min(0); high=region.max(0)+1
        pad=np.ceil(.02*(high-low)).astype(int)
        y0,x0=np.maximum(low-pad,0); y1,x1=np.minimum(high+pad,rgba.shape[:2])
        return rgba[y0:y1,x0:x1]

    def close(self):
        self.plotter.close()


def tile(fig,spec,renderer,volume,lim,unit,*,wells=(),label="",hue="black",error=False,extend="neither",center_label=None):
    ax=fig.add_subplot(spec)
    picture = renderer.render(volume,lim,wells,error=error)
    # Keep the approved tile footprint. Fit the taller real slab image by its
    # physical aspect ratio instead of stretching it to the axes.
    if renderer.elongated:
        pos = spec.get_position(fig)
        height = min(.94,.96*pos.width*fig.get_figwidth()/(
            (picture.shape[1]/picture.shape[0])*pos.height*fig.get_figheight()))
        width = height*(picture.shape[1]/picture.shape[0])*pos.height*fig.get_figheight()/(
            pos.width*fig.get_figwidth())
        ax.imshow(picture,aspect="auto",extent=(.465-width/2,.465+width/2,.455-height/2,.455+height/2))
    else:
        ax.imshow(picture,aspect="auto",extent=(0,.94,0,.94))
    ax.set(xlim=(0,1),ylim=(0,1))
    ax.axis("off")
    center = label.startswith(("Strategy","Static","Three","3-stage","Feedback")) if center_label is None else center_label
    ax.text(.465 if center else .03,.99,label,color=hue,transform=ax.transAxes,
            va="top",ha="center" if center else "left",fontsize=6)
    bar=ax.inset_axes([.875 if renderer.elongated else .916,.018,.029,.122])
    norm=Normalize(*lim)
    cb=fig.colorbar(plt.cm.ScalarMappable(norm=norm,cmap=renderer.cmap),cax=bar,ticks=lim,extend=extend)
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=4.7,length=0,pad=1.2)
    cb.ax.yaxis.set_major_formatter(plt.FormatStrFormatter("%.3g"))
    bar.text(-0.15, 1.24 if extend == "both" else 1.15, unit, transform=bar.transAxes,
             ha="left", va="bottom", fontsize=5.0)
    return ax
