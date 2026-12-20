# Resolve the shared implementation independently of the working directory.
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "package"))
from spherical_overlay import SphereOverlay
from spherical_interface_assembly import assemble_spherical_interface
from performance import LinearSolverContext, combine_interface_and_bulk, configured_threads, append_rigid_body_block
from volume_blocks import VolumeForms

from GenerateBasis import *
from Up_Assemble_fastnew_withpc import *
from GenerateResult import *
from ngsolve import *
from ngsolve.webgui import Draw
import ngsolve
import numpy as np
from itertools import chain
from netgen.meshing import *
from netgen.occ import *
from netgen.csg import *
from typing import Dict
import multiprocessing
from scipy.spatial import Delaunay
import math
import copy
import time
from netgen.read_gmsh import ReadGmsh
def Search_BND(mesh):
    class BNDInfo:
            def __init__(self,BND_V_list=None,BND_FE_list=None,BND_FEV_list=None,BND_FV_list=None):
                self.BND_V_list = BND_V_list
                self.BND_FE_list = BND_FE_list
                self.BND_FEV_list = BND_FEV_list
                self.BND_FV_list = BND_FV_list

    BNDDir: Dict[str, BNDInfo] = {}
    all_bnames = mesh.GetBoundaries()
# tuple. example of mesh.GetBoundaries()
# ('outer', 'outer', 'outer', 'outer', 'outer', 'outer', 'Ob_cylinder')
# after np.unique becomes ['Ob_cylinder' 'outer']

    for bname in np.unique(all_bnames):
        bnd_FV_list = []
        bnd_FE_list = []
        bnd_FEV_list = []
        indices = [index for index, name in enumerate(all_bnames) if name == bname]  #将所有名称为bname的边界在all_bnames中的索引提取出来
        for edg in mesh.Elements(BND):  #在面边界上的所有单元
            if edg.index in indices:
                # 循环每个mesh.Elements(BND)中的元素，实际上即循环每个边界面单元的Element
                '''
                edg.edges生成的为边界单元的边NodeID
                也可通过下述操作实现
                meshF = mesh[edg]
                meshF.edges

                '''
                # 生成相应边界面元的三个顶点
                bnd_FV_list.append([v.nr for v in edg.vertices])
                # E0_v,E1_v,E2_v分别为面单元三个线边界对应的顶点
                meshE0 = mesh[edg.edges[0]]
                E0_v = [v.nr for v in meshE0.vertices]

                meshE1 = mesh[edg.edges[1]]
                E1_v = [v.nr for v in meshE1.vertices]

                meshE2 = mesh[edg.edges[2]]
                E2_v = [v.nr for v in meshE2.vertices]

                # 将线边界信息粘合在一起，[0-1]为E0节点信息，[2-3]为E1节点信息，[4-5]为E2节点信息，
                E_v = E0_v+E1_v+E2_v
            
                bnd_FE_list.append([edg.edges[0].nr, edg.edges[1].nr, edg.edges[2].nr]) 
                #每个主元素都为[num0,num1,num2],代表面单元三条边的索引
                #对于此时情况 edg.facets 与 edg.edges 的效果是一致的, 生成边界面单元边界NodeId  例 (E1,E32,E0)


                bnd_FEV_list.append(E_v)
                #每个主元素都为[num0,num1,num2,num3,num4,num5]，其中[num0,num1]，[num2,num3]，[num4,num5]为E0，E1，E2对应顶点信息
        #将bnd_FEV_list所有可迭代元素提取,放入bnd_vlist_vector中
        bnd_vlist_vector = list((chain.from_iterable(bnd_FEV_list)))
        #除去重复值
        bnd_vlist_vector_norepeat = list(dict.fromkeys(bnd_vlist_vector))
        # print(bnd_vlist_vector)
        BNDDir[bname] = BNDInfo(BND_V_list = bnd_vlist_vector_norepeat, BND_FV_list = bnd_FV_list, BND_FE_list = bnd_FE_list, BND_FEV_list = bnd_FEV_list)
    return BNDDir

def Pos_Transformer(Pos_GF,dim=None):

    #如果Pos_GF对应的函数为(u(x,y),v(x,y)),Pos_GF.dim对应值域维度，我们对2维情况进行讨论.
    #Pos_GF.vec 对应函数在各个有限元节点处的取值，排序为u(p1)u(p2)u(p3)u(p4)....v(p1)v(p2)v(p3)v(p4)....，如果使用Reshape(N_P).Numpy.copy刚好为[[u(p1)u(p2)u(p3)u(p4)....],[v(p1)v(p2)v(p3)v(p4)....]]
    #最后生成的coords.T即求转置 [[u(p1),v(p1)], [u(p2),v(p2)], [u(p3),v(p3)],....]
    if dim is None:
        dim = Pos_GF.dim
    else:
        assert(Pos_GF.dim == dim)
    N = int(len(Pos_GF.vec)/dim)
    coords = Pos_GF.vec.Reshape(N).NumPy().copy()
    return coords.T

def Dof_loca(fes, BND_name):
    #用来记录所有AI处的顶点标号
    AI_vertices = []

    #通过遍历所有球面边界单元，添加顶点信息
    for face in fes.Elements(BND):
        if face.mat == BND_name:
            # print(face.vertices)
            AI_vertices.append(face.vertices[0].nr)
            AI_vertices.append(face.vertices[1].nr)
            AI_vertices.append(face.vertices[2].nr)
    # print(AI_vertices)        
    #记录边界顶点（AI），从小到大排序，无重复（此处操作没有必要）        
    Bnd_vertices = np.sort(np.unique(AI_vertices))

    #记录所有单元的节点标号    [ Cell1[v,v,v,v], Cell2[v,v,v,v], Cell3[v,v,v,v], ...... ]
    El_vertices = np.array([[ii.nr for ii in el.vertices] for el in fes.Elements(VOL)])

    #判断每个节点是否在边界节点集合内，是为1，否为0
    result = np.isin(El_vertices, Bnd_vertices).astype(int)

    #计算列和，列和为3证明其对应行为边界单元
    v_con_num = np.sum(result, axis=1)

    #记录位置，loca为相对于所有体单元的位置
    loca = np.where(v_con_num == 3)[0]

    #边界体单元顶点
    Bnd_El_vertices = El_vertices[loca,:]

    el_inf = list(fes.Elements(VOL))
    dof_inf = []

    loca_gobal = []
    #遍历所有边界单元，寻找其与那个边界体单元对应
    for face in fes.Elements(BND):
        if face.mat == BND_name:
            #某边界单元节点
            vs = np.array([face.vertices[0].nr,face.vertices[1].nr,face.vertices[2].nr])
            #判断所有边界体单元节点是否在此边界单元节点内
            result = np.isin(Bnd_El_vertices, vs).astype(int)
            #求和，如果为3，证明此边界单元对应该体单元
            v_con_num = np.sum(result, axis=1)
            #loca0的位置为该体单元在所有边界体单元的位置
            loca0 = np.where(v_con_num == 3)[0]
            #该体单元的自由度信息, loca0[0]为与该边界单元对应的边界体单元位置, loca[loca0[0]]为与该边界单元对应的全部边界单元位置
            dof_inf.append(el_inf[loca[loca0[0]]].dofs)
            #边界单元与体单元的对应关系，默认边界单元排序为[0,1,2,3,4,5,6,.....], loca_gobal为与之对应的体单元编号
            loca_gobal.append(loca[loca0[0]])
    return loca_gobal, dof_inf

def RotatoInSphere(h, mesh_ro):
    bnd_FV_list = []
    for edg in mesh_ro.Elements(BND):  #在面边界上的所有单元
        bnd_FV_list.append([v.nr for v in edg.vertices])
    mesh_in = Mesh(dim=3)
    fd_in1 = mesh_in.Add (FaceDescriptor(bc= 1,domin=1, domout=0,surfnr=1))
    fd_in2 = mesh_in.Add (FaceDescriptor(bc= 2,domin=1, domout=0,surfnr=2))

    AI_sphere = Sphere(Pnt(0,0,0), 0.12).bc('sphere')    
    geo = CSGeometry()
    geo.Add (AI_sphere.mat("in_space"))
    geomesh = geo.GenerateMesh(maxh=h)
    mesh_sphere = ngsolve.Mesh(geomesh)
    
    BNDDir_sphere = Search_BND(mesh_sphere)
    pmap_in2 = {}
    sphere_pnum = 0
    for el in BNDDir_sphere['sphere'].BND_FV_list:
        for ii in el:
            if (ii not in pmap_in2):
                v = mesh_sphere.vertices[ii].point
                pmap_in2[ii] = mesh_in.Add(MeshPoint(netgen.meshing.Pnt(*v)))
                sphere_pnum += 1
    for el in BNDDir_sphere['sphere'].BND_FV_list:
        mesh_in.Add (Element2D (fd_in1, [pmap_in2[v] for v in el]))
    
    pmap_in = {}
    for el in bnd_FV_list:
        for ii in el:
            if (ii not in pmap_in):
                v = mesh_ro.vertices[ii].point
                pmap_in[ii] = mesh_in.Add(MeshPoint(netgen.meshing.Pnt(*v)))
    for el in bnd_FV_list:
        mesh_in.Add (Element2D (fd_in2, [pmap_in[v] for v in el[::-1]]))
        
        
    mesh_in.GenerateVolumeMesh()
    mesh_in.SetBCName(0,"sphere")
    mesh_in.SetBCName(1,"rotator")
    mesh_in = ngsolve.Mesh(mesh_in) 
    # Draw(mesh_in, height = '3vh')

    
    return mesh_in, sphere_pnum

def SphereInCube(mesh_in, mesh_out):
    mesh_Out = Mesh(dim=3)
    fd_sphere = mesh_Out.Add (FaceDescriptor(bc= 1,domin=1, domout=0,surfnr=1))
    fd_xmin = mesh_Out.Add (FaceDescriptor(bc= 2,domin=1, domout=0,surfnr=2))
    fd_xmax = mesh_Out.Add (FaceDescriptor(bc= 3,domin=1, domout=0,surfnr=3))
    fd_ymin = mesh_Out.Add (FaceDescriptor(bc= 4,domin=1, domout=0,surfnr=4))
    fd_ymax = mesh_Out.Add (FaceDescriptor(bc= 5,domin=1, domout=0,surfnr=5))
    fd_zmin = mesh_Out.Add (FaceDescriptor(bc= 6,domin=1, domout=0,surfnr=6))
    fd_zmax = mesh_Out.Add (FaceDescriptor(bc= 7,domin=1, domout=0,surfnr=7))

    BNDDir_in = Search_BND(mesh_in)
    BNDDir_out = Search_BND(mesh_out)


    pmap_in = {}
    for el in BNDDir_in['sphere'].BND_FV_list:
        for ii in el:
            if (ii not in pmap_in):
                v = mesh_in.vertices[ii].point
                pmap_in[ii] = mesh_Out.Add(MeshPoint(netgen.meshing.Pnt(*v)))
    for el in BNDDir_in['sphere'].BND_FV_list:
        mesh_Out.Add (Element2D (fd_sphere, [pmap_in[v] for v in el[::-1]])) 
        
    pmap_out = {}
    for el in BNDDir_out['xmin'].BND_FV_list:
        for ii in el:
            if (ii not in pmap_out):
                v = mesh_out.vertices[ii].point
                pmap_out[ii] = mesh_Out.Add(MeshPoint(netgen.meshing.Pnt(*v)))
    for el in BNDDir_out['xmin'].BND_FV_list:
        mesh_Out.Add (Element2D (fd_xmin, [pmap_out[v] for v in el])) 
        
    for el in BNDDir_out['xmax'].BND_FV_list:
        for ii in el:
            if (ii not in pmap_out):
                v = mesh_out.vertices[ii].point
                pmap_out[ii] = mesh_Out.Add(MeshPoint(netgen.meshing.Pnt(*v)))
    for el in BNDDir_out['xmax'].BND_FV_list:
        mesh_Out.Add (Element2D (fd_xmax, [pmap_out[v] for v in el])) 

    for el in BNDDir_out['ymin'].BND_FV_list:
        for ii in el:
            if (ii not in pmap_out):
                v = mesh_out.vertices[ii].point
                pmap_out[ii] = mesh_Out.Add(MeshPoint(netgen.meshing.Pnt(*v)))
    for el in BNDDir_out['ymin'].BND_FV_list:
        mesh_Out.Add (Element2D (fd_ymin, [pmap_out[v] for v in el])) 

    for el in BNDDir_out['ymax'].BND_FV_list:
        for ii in el:
            if (ii not in pmap_out):
                v = mesh_out.vertices[ii].point
                pmap_out[ii] = mesh_Out.Add(MeshPoint(netgen.meshing.Pnt(*v)))
    for el in BNDDir_out['ymax'].BND_FV_list:
        mesh_Out.Add (Element2D (fd_ymax, [pmap_out[v] for v in el])) 
        
    for el in BNDDir_out['zmin'].BND_FV_list:
        for ii in el:
            if (ii not in pmap_out):
                v = mesh_out.vertices[ii].point
                pmap_out[ii] = mesh_Out.Add(MeshPoint(netgen.meshing.Pnt(*v)))
    for el in BNDDir_out['zmin'].BND_FV_list:
        mesh_Out.Add (Element2D (fd_zmin, [pmap_out[v] for v in el])) 

    for el in BNDDir_out['zmax'].BND_FV_list:
        for ii in el:
            if (ii not in pmap_out):
                v = mesh_out.vertices[ii].point
                pmap_out[ii] = mesh_Out.Add(MeshPoint(netgen.meshing.Pnt(*v)))
    for el in BNDDir_out['zmax'].BND_FV_list:
        mesh_Out.Add (Element2D (fd_zmax, [pmap_out[v] for v in el]))  
        
    mesh_Out.GenerateVolumeMesh()
    mesh_Out.SetBCName(0,"sphere")
    mesh_Out.SetBCName(1,"xmin")
    mesh_Out.SetBCName(2,"xmax")
    mesh_Out.SetBCName(3,"ymin")
    mesh_Out.SetBCName(4,"ymax")
    mesh_Out.SetBCName(5,"zmin")
    mesh_Out.SetBCName(6,"zmax")
    mesh_Out = ngsolve.Mesh(mesh_Out)
    return mesh_Out

def MeshCouple(mesh_in, mesh_out, sphere_pnum):
    mesh_all = Mesh(dim=3)
    idx_dom1 = mesh_all.AddRegion("mat_int", dim=3)
    idx_dom2 = mesh_all.AddRegion("mat_ext", dim=3)

    BD_RO = mesh_all.AddRegion("rotator", dim=2)
    BD_SP = mesh_all.AddRegion("sphere", dim=2)
    
    BD_xmin = mesh_all.AddRegion("xmin", dim=2)
    BD_xmax = mesh_all.AddRegion("xmax", dim=2)
    BD_ymin = mesh_all.AddRegion("ymin", dim=2)
    BD_ymax = mesh_all.AddRegion("ymax", dim=2)
    BD_zmin = mesh_all.AddRegion("zmin", dim=2)
    BD_zmax = mesh_all.AddRegion("zmax", dim=2)
    
    Coords_in = np.array([v.point for v in mesh_in.vertices])
    Int_ind = list(range(len(Coords_in)))

    BNDDir_in = Search_BND(mesh_in)
    pnums = []
    pmap_out = {}
    ii = 0
    for pp in mesh_in.vertices:
        if pp.nr < sphere_pnum:
            v = pp.point
            order = mesh_all.Add(MeshPoint(netgen.meshing.Pnt(*v)))
            pnums.append(order)
            pmap_out[ii] = order
            ii += 1
        else:
            v = pp.point
            order = mesh_all.Add(MeshPoint(netgen.meshing.Pnt(*v)))
            pnums.append(order)
    for pp in mesh_out.vertices:
        if pp.nr >= sphere_pnum:
            v = pp.point
            order = mesh_all.Add(MeshPoint(netgen.meshing.Pnt(*v)))
            pnums.append(order)
            pmap_out[ii] = order
            ii += 1


    for el in mesh_in.Elements(VOL):
        mesh_all.Add(Element3D(idx_dom1,[pnums[v.nr] for v in el.vertices]))

    for el in mesh_out.Elements(VOL):
        mesh_all.Add(Element3D(idx_dom2,[pmap_out[v.nr] for v in el.vertices]))
        
    BNDDir_in = Search_BND(mesh_in)
    BNDDir_out = Search_BND(mesh_out)

    for el in BNDDir_in['sphere'].BND_FV_list:
        mesh_all.Add (Element2D (BD_SP, [pnums[v] for v in el]))
    for el in BNDDir_in['rotator'].BND_FV_list:
        mesh_all.Add (Element2D (BD_RO, [pnums[v] for v in el]))
        
    for el in BNDDir_out['xmin'].BND_FV_list:
        mesh_all.Add (Element2D (BD_xmin, [pmap_out[v] for v in el]))
    for el in BNDDir_out['xmax'].BND_FV_list:
        mesh_all.Add (Element2D (BD_xmax, [pmap_out[v] for v in el]))
    for el in BNDDir_out['ymin'].BND_FV_list:
        mesh_all.Add (Element2D (BD_ymin, [pmap_out[v] for v in el]))
    for el in BNDDir_out['ymax'].BND_FV_list:
        mesh_all.Add (Element2D (BD_ymax, [pmap_out[v] for v in el])) 
    for el in BNDDir_out['zmin'].BND_FV_list:
        mesh_all.Add (Element2D (BD_zmin, [pmap_out[v] for v in el]))
    for el in BNDDir_out['zmax'].BND_FV_list:
        mesh_all.Add (Element2D (BD_zmax, [pmap_out[v] for v in el]))  
    mesh_all = ngsolve.Mesh(mesh_all)       
    Draw(mesh_all, height = '3vh')
    return mesh_all, Int_ind

def Rotato(mesh_ro):
    bnd_FV_list = []
    for edg in mesh_ro.Elements(BND):  #在面边界上的所有单元
        bnd_FV_list.append([v.nr for v in edg.vertices])
    mesh_in = Mesh(dim=3)
    fd_in = mesh_in.Add (FaceDescriptor(bc= 1,domin=1, domout=0,surfnr=1))

    pmap_in = {}
    for el in bnd_FV_list:
        for ii in el:
            if (ii not in pmap_in):
                v = mesh_ro.vertices[ii].point
                pmap_in[ii] = mesh_in.Add(MeshPoint(netgen.meshing.Pnt(*v)))
    for el in bnd_FV_list:
        mesh_in.Add (Element2D (fd_in, [pmap_in[v] for v in el])) 
    mesh_in.GenerateVolumeMesh()
    mesh_in = ngsolve.Mesh(mesh_in)
    # Draw(mesh_in, height = '3vh')
    return mesh_in

h = 0.007

ngmesh_out = ReadGmsh("ex3.msh")
ngmesh_out.SetBCName(0,"xmin")
ngmesh_out.SetBCName(1,"ymin")
ngmesh_out.SetBCName(2,"zmin")
ngmesh_out.SetBCName(3,"zmax")
ngmesh_out.SetBCName(4,"ymax")
ngmesh_out.SetBCName(5,"sphere")
ngmesh_out.SetBCName(6,"sphere")
ngmesh_out.SetBCName(7,"sphere")
ngmesh_out.SetBCName(8,"sphere")
ngmesh_out.SetBCName(9,"sphere")
ngmesh_out.SetBCName(10,"sphere")
ngmesh_out.SetBCName(11,"sphere")
ngmesh_out.SetBCName(12,"sphere")
ngmesh_out.SetBCName(13,"xmax")

mesh_out = ngsolve.Mesh(ngmesh_out)

ngmesh = ReadGmsh("RO2.msh")

mesh_ro = ngsolve.Mesh(ngmesh) #Netgen mesh的NGSolve接口，将数据变为 Ngsolve mesh
mesh_RO = Rotato(mesh_ro)

SetNumThreads(configured_threads())
with TaskManager():
    mesh_In,sphere_pnum = RotatoInSphere(h = h, mesh_ro = mesh_ro)

    mesh_Out = SphereInCube(mesh_In, mesh_out)

    mesh_ALL, Int_ind = MeshCouple(mesh_in=mesh_In, mesh_out=mesh_Out, sphere_pnum=sphere_pnum)

'''
mesh_ALL有七个边界信息，一个AI信息：rotator，xmin, xmax, ymin, ymax, zmin, zmax;   sphere
'''

datadir = '/data/home/boyangyu/MYprogram/Euler_pic/Simulate/PaperEX2_Stage1_T_2'
solu_np = np.load(os.path.join(datadir,'solu.npy'))
Coord_old = np.load(os.path.join(datadir,'Coord_old.npy'))
Ori_CoordsInt = np.load(os.path.join(datadir,'Ori_CoordsInt.npy'))
I_r = np.load(os.path.join(datadir,'I_r.npy'))
# I_r = I_r/200
I_r = I_r/100
soldata = np.load(os.path.join(datadir,'soldata.npy'),allow_pickle=True).item()

start_time = soldata['t'][-1]
omega_x = soldata['omega_x'][-1]
omega_y = soldata['omega_y'][-1]
omega_z = soldata['omega_z'][-1]

tau = Parameter(0) # 时间步长
mu = 0.01 # 方程参数mu
T = 2 # 时间终止时刻
f1,f2,f3 = 0,0,0
RhsFunc1 = CF((f1,f2,f3))  # 方程右端源项
RhsFunc2 = CF(0)  # 方程右端源项
RhsFunc3 = CF(0)  # 方程右端源项

pvdsave = True # 储存vtu文件

# 分别定义内部区域的有限元空间以及外部区域的速度有限元空间, 并使用Compress改善内存使用
Vfes_int = Compress(VectorH1(mesh_ALL, definedon="mat_int", order=2, dirichlet="rotator"))
Vfes_ext = Compress(VectorH1(mesh_ALL, definedon="mat_ext", order=2, dirichlet="xmin|xmax|ymin|ymax|zmin|zmax"))

# 内外区域有限元空间合并
Vfes_all = Vfes_int * Vfes_ext

#向量空集的总自由度，先排U再排p，所以要记录
num_Vdof = Vfes_all.ndof

# 速度函数
U_n = GridFunction(Vfes_all)
Vx_n = GridFunction(Vfes_all)
Vy_n = GridFunction(Vfes_all)
Vz_n = GridFunction(Vfes_all)
# 有限元空间类型，用来表示标量有限元空间，后面用来表示lambda和mu
Cspace = NumberSpace(mesh_ALL)

# 应该为网格形变函数空间，只需要在单元顶点处进行变化，所以此处order=1
V_Deform = Compress(VectorH1(mesh_ALL, definedon="mat_int", order=1))

# 新旧网格的形变函数
deform_old = GridFunction(V_Deform)
deform_new = GridFunction(V_Deform)

# 此处利用函数生成内部区域节点信息
Int_P = GridFunction(V_Deform)
Int_P.Set(CF((x,y,z)),definedon="mat_int")

#最终得到的为所有内部区域计算节点的坐标值，因为其函数为CF(x,y,z)
Int_Coords = Pos_Transformer(Int_P)

#记录网格节点信息
Coords = np.array([v.point for v in mesh_ALL.vertices])
CoordsInt = copy.deepcopy(Coords)
CoordsExt = copy.deepcopy(Coords)

#利用内部节点编号获得内部节点坐标
# Ori_CoordsInt = copy.deepcopy(CoordsInt[Int_ind,:])

# 网格变换函数
w = GridFunction(V_Deform)

# 新项
xGamma =  GridFunction(Vfes_all)
yGamma =  GridFunction(Vfes_all)
zGamma =  GridFunction(Vfes_all)

# 分别定义内部区域的有限元空间以及外部区域的压力有限元空间
pfes_int = Compress(H1(mesh_ALL, definedon="mat_int", order=1))
pfes_ext = Compress(H1(mesh_ALL, definedon="mat_ext", order=1))
# 全局压力空间
pfes_all = pfes_int * pfes_ext

# 全计算空间
fes = Vfes_all*pfes_all*Cspace

# 速度，压力的检验函数空间和试探函数空间
all_dof = fes.ndof
u_I,u_O,p_I,p_O,C_trial = fes.TrialFunction()
v_I,v_O,q_I,q_O,C_test = fes.TestFunction()

# 压力空间在全计算区域积分为0所对应的双线性形式
volume = VolumeForms(fes, Vfes_all, pfes_all, Cspace, U_n, w, tau, mu,
                     RhsFunc1, RhsFunc2, RhsFunc3)
B_uv, B_uv_2 = volume.mass, volume.momentum
B_vp, B_uq = volume.gradient, volume.divergence
B_Ctrial_q, B_Ctest_p = volume.mean_column, volume.mean_row
Rhs_u_old, Rhs_F = volume.old_rhs, volume.source_rhs

Ntset = 80 # 时间层数目
t_old = 0 # 前时间层时刻
dt = T/Ntset # 时间步长
tau.Set(dt) # 将步长设置给tau

mesh_ALL.UnsetDeformation() #初始化网格，消除形变
# Reuse invariant mass and pressure-mean matrices on the reference mesh.
B_uv.Assemble()
Matuv_old = B_uv.mat.CreateMatrix()
B_Ctrial_q.Assemble()
B_Ctest_p.Assemble()
linear_solver = LinearSolverContext(mesh_ALL, [Vfes_int, Vfes_ext],
                                    [pfes_int, pfes_ext], dt, mu, preferred_inverse="pardiso")

# 速度U的初值
U_n.vec.data = BaseVector(solu_np)
# 后面用来定义速度u以及p的Dirichlet边界条件
gfu = GridFunction(fes)

# 速度u以及压力p的可视化
Visual_V_Deform = Compress(VectorH1(mesh_In, order=1))
Deform_Visual = GridFunction(Visual_V_Deform)

Visual_Int = Compress(H1(mesh_In, order=2))
Visual_Out = Compress(H1(mesh_Out, order=2))
Vector_Visual_Int = Compress(VectorH1(mesh_In, order=2))
Vector_Visual_Out = Compress(VectorH1(mesh_Out, order=2))


u_in = GridFunction(Vector_Visual_Int)
u_out = GridFunction(Vector_Visual_Out)

num_in_ux = GridFunction(Visual_Int)
num_in_uy = GridFunction(Visual_Int)
num_in_uz = GridFunction(Visual_Int)
num_out_ux = GridFunction(Visual_Out)
num_out_uy = GridFunction(Visual_Out)
num_out_uz = GridFunction(Visual_Out)

exact_in_ux = GridFunction(Visual_Int)
exact_in_uy = GridFunction(Visual_Int)
exact_in_uz = GridFunction(Visual_Int)
exact_out_ux = GridFunction(Visual_Out)
exact_out_uy = GridFunction(Visual_Out)
exact_out_uz = GridFunction(Visual_Out)

Visual_Int_1 = Compress(H1(mesh_In, order=1))
Visual_Out_1 = Compress(H1(mesh_Out, order=1))

num_in_p = GridFunction(Visual_Int_1)
num_out_p = GridFunction(Visual_Out_1)

exact_in_p = GridFunction(Visual_Int_1)
exact_out_p = GridFunction(Visual_Out_1)

N1_in = len(num_in_ux.vec.data)
N1_out = len(num_out_ux.vec.data)
N2_in = len(num_in_p.vec.data)
N2_out = len(num_out_p.vec.data)

'''
区域及网格剖分信息！！！！，先编写程序主体部分，此处最后处理
'''
####################################################################################
#人工界面处的界面二维单元节点Coord1，Coord2，Coord3
# Keep each side's face order aligned with Dof_loca and its bulk polynomials.
inner_face_vertices = np.array([[v.nr for v in face.vertices]
                                for face in Vfes_int.Elements(BND) if face.mat == 'sphere'])
outer_face_vertices = np.array([[v.nr for v in face.vertices]
                                for face in Vfes_ext.Elements(BND) if face.mat == 'sphere'])
r = 0.12
interface_quadrature_order = 6  # Gauss points per Duffy coordinate on each planar triangle
sphere_overlay = SphereOverlay(CoordsExt[outer_face_vertices], radius=r,
                               quadrature_order=interface_quadrature_order)
#寻找人工界面处边界二维三角形单元分别与哪个四面体单元对应
# p_dof_inf_int[ii] p_dof_inf_out[ii] V_dof_inf_int[ii] V_dof_inf_out[ii] 为第ii个边界三角形单元所对应的内外四面体单元的自由度
# p_loca_gobal_int[ii] = V_loca_gobal_int[ii]， p_loca_gobal_ext[ii] = V_loca_gobal_ext[ii] 为第ii个边界三角形单元所对应的内外四面体单元的标号
p_loca_gobal_int, p_dof_inf_int = Dof_loca(fes = pfes_int, BND_name='sphere')
p_loca_gobal_out, p_dof_inf_out = Dof_loca(fes = pfes_ext, BND_name='sphere')

V_loca_gobal_int, V_dof_inf_int = Dof_loca(fes = Vfes_int, BND_name='sphere')
V_loca_gobal_out, V_dof_inf_out = Dof_loca(fes = Vfes_ext, BND_name='sphere')
#内部四面体单元个数
el_int_num = len(list(pfes_int.Elements(VOL)))

#由于在生成网格时，先导入内部四面体，再导入外部四面体，所以外部的四面体单元标号应全部加上el_int_num
el_int_tab = p_loca_gobal_int
el_ext_tab = list(map(lambda x: x+el_int_num, p_loca_gobal_out))

#内部边界单元速度节点自由度
V_dof_int = np.array(V_dof_inf_int)

#所有内部单元速度自由度
Vin_dof_num = Vfes_int.ndof

#外部边界单元速度节点自由度，按照排序，加上Vin_dof_num
V_dof_out = np.array(V_dof_inf_out)+Vin_dof_num

#所有外部单元速度自由度
Vout_dof_num = Vfes_ext.ndof

#内部边界单元压力节点自由度
p_dof_int = np.array(p_dof_inf_int)+Vin_dof_num+Vout_dof_num

#所有外部单元速度自由度
pin_dof_num = pfes_int.ndof

#外部边界单元压力节点自由度
p_dof_out = np.array(p_dof_inf_out)+Vin_dof_num+Vout_dof_num+pin_dof_num



el_all = list(mesh_ALL.Elements(VOL))
#构造全1列向量，其元素个数为网格节点数目，目标为加在节点坐标最后，方便计算基函数
one_col = np.ones((len(CoordsExt),1))
CoordsExt_extend = np.concatenate((CoordsExt,one_col), axis=1)
outel_inf_matrix = []
for ii in el_ext_tab:
    outel_inf_matrix.append(np.array([CoordsExt_extend[el_all[ii].vertices[0].nr,:], CoordsExt_extend[el_all[ii].vertices[1].nr,:], \
                                      CoordsExt_extend[el_all[ii].vertices[2].nr,:], CoordsExt_extend[el_all[ii].vertices[3].nr,:]]))
outel_inf_matrix = np.array(outel_inf_matrix)
#顶点基函数的系数矩阵
outcoe_matrix = np.linalg.inv(outel_inf_matrix)

def Basisfunc_value(coe_matrix, position, Px, Py, Pz):
    #边界单元对应四面体第一个节点的基函数系数
    coe0 = coe_matrix@np.array([1,0,0,0])
    #将系数扩展为与积分节点匹配的个数
    coe0_all = coe0[position,:]

    coe1 = coe_matrix@np.array([0,1,0,0])
    coe1_all = coe1[position,:]

    coe2 = coe_matrix@np.array([0,0,1,0])
    coe2_all = coe2[position,:]

    coe3 = coe_matrix@np.array([0,0,0,1])
    coe3_all = coe3[position,:]

    #坐标降维
    Px_1d = Px.ravel()
    Py_1d = Py.ravel()
    Pz_1d = Pz.ravel()

    #顶点处基函数在积分节点的取值
    value_V0 = (coe0_all[:,0]*Px_1d + coe0_all[:,1]*Py_1d + coe0_all[:,2]*Pz_1d + coe0_all[:,3]).reshape(-1,1)
    value_V1 = (coe1_all[:,0]*Px_1d + coe1_all[:,1]*Py_1d + coe1_all[:,2]*Pz_1d + coe1_all[:,3]).reshape(-1,1)
    value_V2 = (coe2_all[:,0]*Px_1d + coe2_all[:,1]*Py_1d + coe2_all[:,2]*Pz_1d + coe2_all[:,3]).reshape(-1,1)
    value_V3 = (coe3_all[:,0]*Px_1d + coe3_all[:,1]*Py_1d + coe3_all[:,2]*Pz_1d + coe3_all[:,3]).reshape(-1,1)

    #将取值组装在一起
    value_P = np.hstack((value_V0,value_V1,value_V2,value_V3))
    #将取值组装在一起
    value_press = value_P
    #将中点处基函数在积分节点的取值组装在value_P
    mv_relation = [[3,0],[3,1],[3,2],[0,1],[0,2],[1,2]]
    for relation in mv_relation:
        value = (-0.5*value_P[:,relation[0]]*value_P[:,relation[1]]).reshape(-1,1)
        value_P = np.hstack((value_P,value))
    'value_P = [V0,V1,V2,V3,M0,M1,M2,M3,M4,M5]'

    value_V0x = coe0_all[:,0].reshape(-1,1)
    value_V0y = coe0_all[:,1].reshape(-1,1)
    value_V0z = coe0_all[:,2].reshape(-1,1)
    value_V1x = coe1_all[:,0].reshape(-1,1)
    value_V1y = coe1_all[:,1].reshape(-1,1)
    value_V1z = coe1_all[:,2].reshape(-1,1)
    value_V2x = coe2_all[:,0].reshape(-1,1)
    value_V2y = coe2_all[:,1].reshape(-1,1)
    value_V2z = coe2_all[:,2].reshape(-1,1)
    value_V3x = coe3_all[:,0].reshape(-1,1)
    value_V3y = coe3_all[:,1].reshape(-1,1)
    value_V3z = coe3_all[:,2].reshape(-1,1)

    value_Grad_Px = np.hstack((value_V0x,value_V1x,value_V2x,value_V3x))
    value_Grad_Py = np.hstack((value_V0y,value_V1y,value_V2y,value_V3y))
    value_Grad_Pz = np.hstack((value_V0z,value_V1z,value_V2z,value_V3z))

    mv_relation = [[3,0],[3,1],[3,2],[0,1],[0,2],[1,2]]
    for relation in mv_relation:
        value_x = ( -0.5 * value_Grad_Px[:,relation[0]] * value_P[:,relation[1]] - 0.5 * value_P[:,relation[0]] * value_Grad_Px[:,relation[1]] ).reshape(-1,1)
        value_y = ( -0.5 * value_Grad_Py[:,relation[0]] * value_P[:,relation[1]] - 0.5 * value_P[:,relation[0]] * value_Grad_Py[:,relation[1]] ).reshape(-1,1)
        value_z = ( -0.5 * value_Grad_Pz[:,relation[0]] * value_P[:,relation[1]] - 0.5 * value_P[:,relation[0]] * value_Grad_Pz[:,relation[1]] ).reshape(-1,1)
        value_Grad_Px = np.hstack((value_Grad_Px,value_x))
        value_Grad_Py = np.hstack((value_Grad_Py,value_y))
        value_Grad_Pz = np.hstack((value_Grad_Pz,value_z))
    
    return value_press, value_P, value_Grad_Px, value_Grad_Py, value_Grad_Pz



step = 0
fName = '/Simulate/PaperEX2_Stage2_T_{}'.format(
        T).replace('.','_')
Base_Dir = '/data/home/boyangyu/MYprogram/Euler_pic{}'.format(fName)
# print(Base_Dir)
savefunc_obj1 = Vtk_out([T],[100],os.path.join(Base_Dir,'fig_in'))
savefunc_obj2 = Vtk_out([T],[100],os.path.join(Base_Dir,'fig_out'))
Fluid_Eng, Omega_x, Omega_y, Omega_z, T_Set, Total_Eng = [],[],[],[],[],[]
SetNumThreads(configured_threads())

with TaskManager():
    while t_old < T and abs(T-t_old)>1e-10:
        start_all_time = time.time()
        t_old += dt
        step += 1
        print(step)

        omega = sqrt(omega_z**2 + omega_y**2 + omega_x**2)
        ro_theta = omega*dt
        nx = omega_x/omega
        ny = omega_y/omega
        nz = omega_z/omega
        
        R = np.array([[np.cos(ro_theta) + nx**2*(1-np.cos(ro_theta)),     nx*ny*(1-np.cos(ro_theta)) - nz*np.sin(ro_theta),  nx*nz*(1-np.cos(ro_theta)) + ny*np.sin(ro_theta)],
                      [ny*nx*(1-np.cos(ro_theta)) + nz*np.sin(ro_theta),  np.cos(ro_theta) + ny**2*(1-np.cos(ro_theta)),     ny*nz*(1-np.cos(ro_theta)) - nx*np.sin(ro_theta)],
                      [nz*nx*(1-np.cos(ro_theta)) - ny*np.sin(ro_theta),  nz*ny*(1-np.cos(ro_theta)) + nx*np.sin(ro_theta),  np.cos(ro_theta) + nz**2*(1-np.cos(ro_theta))   ]])
        #当前惯性张量
        I_r = R @ I_r @ R.transpose()
        
        Coord_new = Coord_old @ R.transpose()
        old_coords_dif = Coord_old - Int_Coords
        new_coords_dif = Coord_new - Int_Coords
        
        deform_old.vec.data = BaseVector(old_coords_dif.flatten('F'))
        deform_new.vec.data = BaseVector(new_coords_dif.flatten('F'))
        Deform_Visual.vec.data = BaseVector(new_coords_dif.flatten('F'))
        new_pos = Coord_new
        
        #旋转速度n \times (x,y,z)
        ang_vel = new_pos@np.array([[0,nz,-ny],[-nz,0,nx],[ny,-nx,0]])*omega
        w.vec.data = BaseVector(ang_vel.flatten('F'))

        Ori_CoordsInt = Ori_CoordsInt @ R.transpose()
        CoordsInt[Int_ind,:] = Ori_CoordsInt

        # Rebuild spherical overlap patches at the current rigid rotation.
        interface_rule = sphere_overlay.quadrature(CoordsInt[inner_face_vertices])

        #在前一层网格下生成装配列向量
        mesh_ALL.SetDeformation(deform_old)
        Rhs_u_old.Assemble()

        #在当前层网格下生成装配矩阵
        mesh_ALL.SetDeformation(deform_new)
        mesh_In.SetDeformation(Deform_Visual)
        
        
        xGamma.components[0].Set(CF((0,-z,y)),definedon=mesh_ALL.Boundaries('rotator'))
        yGamma.components[0].Set(CF((z,0,-x)),definedon=mesh_ALL.Boundaries('rotator'))
        zGamma.components[0].Set(CF((-y,x,0)),definedon=mesh_ALL.Boundaries('rotator'))
        
        vx_np = np.zeros(all_dof)
        vy_np = np.zeros(all_dof)
        vz_np = np.zeros(all_dof)
        
        vx_np[:Vfes_all.ndof] = xGamma.vec.FV().NumPy().copy()
        vy_np[:Vfes_all.ndof] = yGamma.vec.FV().NumPy().copy()
        vz_np[:Vfes_all.ndof] = zGamma.vec.FV().NumPy().copy()
        
        vx = BaseVector(vx_np)
        vy = BaseVector(vy_np)
        vz = BaseVector(vz_np)
        
        Vx_n.vec.data = volume.velocity_mass_product(Matuv_old, vx)
        Vy_n.vec.data = volume.velocity_mass_product(Matuv_old, vy)
        Vz_n.vec.data = volume.velocity_mass_product(Matuv_old, vz)
        
        unvxOmen = InnerProduct(U_n.vec,Vx_n.vec)
        unvyOmen = InnerProduct(U_n.vec,Vy_n.vec)
        unvzOmen = InnerProduct(U_n.vec,Vz_n.vec)
        
        [BilinearForm.Assemble() for BilinearForm in [Rhs_F,B_uv_2,B_vp,B_uq]]
        CoordsInt_extend = np.concatenate((CoordsInt,one_col), axis=1)
        inel_inf_matrix = []
        for ii in el_int_tab:
            inel_inf_matrix.append(np.array([CoordsInt_extend[el_all[ii].vertices[0].nr,:], CoordsInt_extend[el_all[ii].vertices[1].nr,:], \
                                             CoordsInt_extend[el_all[ii].vertices[2].nr,:], CoordsInt_extend[el_all[ii].vertices[3].nr,:]]))
        inel_inf_matrix = np.array(inel_inf_matrix)
        #顶点基函数的系数矩阵
        incoe_matrix = np.linalg.inv(inel_inf_matrix)
        # Integrate one overlap patch at a time using the common gnomonic rule.
        interface_matrix = assemble_spherical_interface(
            interface_rule, incoe_matrix, outcoe_matrix,
            V_dof_int, V_dof_out, p_dof_int, p_dof_out,
            U_n.vec.FV().NumPy(), r, mu, h, all_dof, Basisfunc_value,
            penalty=1)
        print('Start Assemble')
        start_assemble_time = time.time()
        K = combine_interface_and_bulk(interface_matrix, [Matuv_old,
            B_uv_2.mat, B_vp.mat, B_uq.mat, B_Ctrial_q.mat, B_Ctest_p.mat], offsets=volume.offsets)
        print('End Assemble')
        end_assemble_time = time.time()
        print(f"Assemble Time：{end_assemble_time - start_assemble_time}s") 
        
        xBV_np = np.zeros(all_dof)
        xBV_np[:Vfes_all.ndof] = xGamma.vec.FV().NumPy().copy()
        xBDindex = xBV_np.nonzero()[0]
        xBV = BaseVector(xBV_np)
        xBVcol = BaseVector(K*xBV)
        xBVcol_ind = xBVcol.FV().NumPy().nonzero()[0]
        xBVrow = BaseVector(K.T*xBV)
        xBVrow_ind = xBVrow.FV().NumPy().nonzero()[0]
        
        yBV_np = np.zeros(all_dof)
        yBV_np[:Vfes_all.ndof] = yGamma.vec.FV().NumPy().copy()
        yBDindex = yBV_np.nonzero()[0]
        yBV = BaseVector(yBV_np)
        yBVcol = BaseVector(K*yBV)
        yBVcol_ind = yBVcol.FV().NumPy().nonzero()[0]
        yBVrow = BaseVector(K.T*yBV)
        yBVrow_ind = yBVrow.FV().NumPy().nonzero()[0]
        
        
        zBV_np = np.zeros(all_dof)
        zBV_np[:Vfes_all.ndof] = zGamma.vec.FV().NumPy().copy()
        zBDindex = zBV_np.nonzero()[0]
        zBV = BaseVector(zBV_np)
        zBVcol = BaseVector(K*zBV)
        zBVcol_ind = zBVcol.FV().NumPy().nonzero()[0]
        zBVrow = BaseVector(K.T*zBV)
        zBVrow_ind = zBVrow.FV().NumPy().nonzero()[0]
        
        xxBVcorner = InnerProduct(xBV, xBVcol)
        xyBVcorner = InnerProduct(xBV, yBVcol)
        xzBVcorner = InnerProduct(xBV, zBVcol)
        
        yxBVcorner = InnerProduct(yBV, xBVcol)
        yyBVcorner = InnerProduct(yBV, yBVcol)
        yzBVcorner = InnerProduct(yBV, zBVcol)
        
        zxBVcorner = InnerProduct(zBV, xBVcol)
        zyBVcorner = InnerProduct(zBV, yBVcol)
        zzBVcorner = InnerProduct(zBV, zBVcol)
        
        T_vec = (I_r @ np.array([[omega_x],[omega_y],[omega_z]])).ravel()
        
        BB_val = np.array([xxBVcorner+I_r[0,0]/dt,           xyBVcorner+I_r[0,1]/dt+T_vec[2],  xzBVcorner+I_r[0,2]/dt-T_vec[1],
                           yxBVcorner+I_r[1,0]/dt-T_vec[2],  yyBVcorner+I_r[1,1]/dt,           yzBVcorner+I_r[1,2]/dt+T_vec[0],
                           zxBVcorner+I_r[2,0]/dt+T_vec[1],  zyBVcorner+I_r[2,1]/dt-T_vec[0],  zzBVcorner+I_r[2,2]/dt])
        
        print('Start Assemble2')
        start_assemble_time = time.time()
        K = append_rigid_body_block(K,
            np.column_stack([xBVcol.FV().NumPy(), yBVcol.FV().NumPy(), zBVcol.FV().NumPy()]),
            np.vstack([xBVrow.FV().NumPy(), yBVrow.FV().NumPy(), zBVrow.FV().NumPy()]),
            BB_val.reshape(3,3))
        print('End Assemble2')
        end_assemble_time = time.time()
        print(f"Assemble2 Time：{end_assemble_time - start_assemble_time}s") 
        
        print('Start Comput')
        start_comput_time = time.time()

        rhsnp = np.hstack([Rhs_u_old.vec.FV().NumPy()+Rhs_F.vec.FV().NumPy(), np.array([I_r[0,0]/dt*omega_x + I_r[0,1]/dt*omega_y + I_r[0,2]/dt*omega_z + 2*unvxOmen,
                                                                                        I_r[1,0]/dt*omega_x + I_r[1,1]/dt*omega_y + I_r[1,2]/dt*omega_z + 2*unvyOmen,
                                                                                        I_r[2,0]/dt*omega_x + I_r[2,1]/dt*omega_y + I_r[2,2]/dt*omega_z + 2*unvzOmen])])
        rhsval = BaseVector(rhsnp)
        FreeDofs = BitArray(list(fes.FreeDofs())+list([True,True,True]))
        num = BaseVector(linear_solver.solve(K, rhsval.FV().NumPy(), FreeDofs))
        
        print('End Comput')
        end_comput_time = time.time()
        print(f"Comput Time：{end_comput_time - start_comput_time}s")
        
        resDiri_val = num.FV().NumPy()
        
        omega_x = resDiri_val[-3]
        omega_y = resDiri_val[-2]
        omega_z = resDiri_val[-1]
        
        Newres = resDiri_val[:-3]
        
        Newres[xBDindex] += omega_x*xBV_np[xBDindex]
        Newres[yBDindex] += omega_y*yBV_np[yBDindex]
        Newres[zBDindex] += omega_z*zBV_np[zBDindex]
        
        resDiri = BaseVector(Newres)
        
        U_n.vec.data = BaseVector(resDiri.FV().NumPy()[:Vfes_all.ndof])
        
        u_in.vec.data = U_n.vec.data[0 : 3*N1_in]
        u_out.vec.data = U_n.vec.data[3*N1_in : 3*N1_in+3*N1_out]
        num_in_ux.vec.data = U_n.vec.data[0 : N1_in]
        num_in_uy.vec.data = U_n.vec.data[N1_in : 2*N1_in]
        num_in_uz.vec.data = U_n.vec.data[2*N1_in : 3*N1_in]
        num_out_ux.vec.data = U_n.vec.data[3*N1_in : 3*N1_in+N1_out]
        num_out_uy.vec.data = U_n.vec.data[3*N1_in+N1_out : 3*N1_in+2*N1_out]
        num_out_uz.vec.data = U_n.vec.data[3*N1_in+2*N1_out : 3*N1_in+3*N1_out]

        num_in_p.vec.data = BaseVector(resDiri.FV().NumPy()[3*N1_in+3*N1_out : 3*N1_in+3*N1_out+N2_in])
        num_out_p.vec.data = BaseVector(resDiri.FV().NumPy()[3*N1_in+3*N1_out+N2_in : 3*N1_in+3*N1_out+N2_in+N2_out])

        end_all_time = time.time()
        print(f"Total Time：{end_all_time - start_all_time}s")
        omega_vec = np.array([[omega_x],[omega_y],[omega_z]])
        rotate_eng = omega_vec.transpose()@I_r@omega_vec
        
        fluid_eng   = Integrate(InnerProduct(U_n.components[0],U_n.components[0]),mesh_ALL,
                            definedon=mesh_ALL.Materials("mat_int"),element_wise=False)
        fluid_eng  += Integrate(InnerProduct(U_n.components[1],U_n.components[1]),mesh_ALL,
                            definedon=mesh_ALL.Materials("mat_ext"),element_wise=False)
        
        total_eng = fluid_eng + rotate_eng[0,0]
        
        Coord_old = Coord_new
        
        print('fluid eng is {}, omega_x is {}, omega_y is {}, omega_z is {}, total_eng is {}'.format(fluid_eng, omega_x, omega_y, omega_z, total_eng))
        Fluid_Eng.append(fluid_eng)
        Total_Eng.append(total_eng)
        Omega_x.append(omega_x)
        Omega_y.append(omega_y)
        Omega_z.append(omega_z)
        T_Set.append(t_old)
        NumSol_dict = {'t': T_Set, 'fluid_eng': Fluid_Eng, 'omega_x': Omega_x, 'omega_y': Omega_y, 'omega_z': Omega_z, 'total_eng': Total_Eng}
        if pvdsave:
            perform = savefunc_obj1.Output(mesh=mesh_In,tnow=t_old,
                                    function=[u_in, num_in_ux,num_in_uy,num_in_uz,num_in_p], 
                                    names=['Uin','Unumxin','Unumyin','Unumzin','numpin'],
                                    command='')
            perform = savefunc_obj2.Output(mesh=mesh_Out,tnow=t_old,
                                    function=[u_out, num_out_ux,num_out_uy,num_out_uz,num_out_p], 
                                    names=['Uout','Unumxout','Unumyout','Unumzout','numpout'],
                                    command='')
if pvdsave:
    savefunc_obj1.Generate_PVD('in_pic.pvd')
    savefunc_obj2.Generate_PVD('out_pic.pvd')
np.save(file = os.path.join(Base_Dir,'solu.npy'), arr = U_n.vec.FV().NumPy(), allow_pickle=True)
np.save(file = os.path.join(Base_Dir,'soldata.npy'), arr = NumSol_dict, allow_pickle=True)