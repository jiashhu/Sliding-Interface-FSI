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
import os

from cylindrical_interface import LayeredCylinderAssembly
from performance import LinearSolverContext, append_rigid_body_block, combine_interface_and_bulk, configured_threads
from volume_blocks import VolumeForms

cylinder_backend = os.environ.get('FSI_CYLINDER_BACKEND', 'legacy')
if cylinder_backend not in ('legacy', 'cpp', 'compare'):
    raise ValueError('FSI_CYLINDER_BACKEND must be legacy, cpp or compare')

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
def RotatoInCylinder3(msize, mesh_ro, h_out = 0.32, r_out=0.11):
    bnd_FV_list = []
    for edg in mesh_ro.Elements(BND):  #在面边界上的所有单元
        bnd_FV_list.append([v.nr for v in edg.vertices])
    mesh_in = Mesh(dim=3)
    fd_in1 = mesh_in.Add (FaceDescriptor(bc= 1,domin=1, domout=0,surfnr=1))
    fd_in2 = mesh_in.Add (FaceDescriptor(bc= 2,domin=1, domout=0,surfnr=2))
    fd_in3 = mesh_in.Add (FaceDescriptor(bc= 3,domin=1, domout=0,surfnr=3))

    pmap_in = {}
    for el in bnd_FV_list:
        for ii in el:
            if (ii not in pmap_in):
                v = mesh_ro.vertices[ii].point
                pmap_in[ii] = mesh_in.Add(MeshPoint(netgen.meshing.Pnt(*v)))
    for el in bnd_FV_list:
        mesh_in.Add (Element2D (fd_in3, [pmap_in[v] for v in el[::-1]]))    

    cylinder2 = Cylinder(Pnt(0,0,-1), Pnt(0,0,1), r_out).bc('cyl_in')
    cube_out_cut = OrthoBrick( Pnt(-r_out,-r_out,-h_out/2), Pnt(r_out,r_out,h_out/2) ).bc('disc_in')
    cylinder_out = cylinder2*cube_out_cut
    geo = CSGeometry()
    geo.Add (cylinder_out.mat("in_space"))
    geomesh = geo.GenerateMesh(maxh=msize)
    mesh_cy = ngsolve.Mesh(geomesh)
    BNDDir_cy = Search_BND(mesh_cy)
    pmap_in2 = {}
    for el in BNDDir_cy['cyl_in'].BND_FV_list:
        for ii in el:
            if (ii not in pmap_in2):
                v = mesh_cy.vertices[ii].point
                pmap_in2[ii] = mesh_in.Add(MeshPoint(netgen.meshing.Pnt(*v)))
    for el in BNDDir_cy['cyl_in'].BND_FV_list:
        mesh_in.Add (Element2D (fd_in1, [pmap_in2[v] for v in el]))

    for el in BNDDir_cy['disc_in'].BND_FV_list:
        for ii in el:
            if (ii not in pmap_in2):
                v = mesh_cy.vertices[ii].point
                pmap_in2[ii] = mesh_in.Add(MeshPoint(netgen.meshing.Pnt(*v)))
    for el in BNDDir_cy['disc_in'].BND_FV_list:
        mesh_in.Add (Element2D (fd_in2, [pmap_in2[v] for v in el]))
        
        
    mesh_in.GenerateVolumeMesh()
    mesh_in.SetBCName(0,"cyl_in")
    mesh_in.SetBCName(1,"disc_in")
    mesh_in.SetBCName(2,"rotator_in")
    mesh_in = ngsolve.Mesh(mesh_in) 
    Draw(mesh_in, height = '3vh')
    return mesh_in
def CylinderInCylinder3(msize, r_circ_in, r_circ_out = 0.14, min_co=(-1,-1,-0.16), max_co=(1,1,0.16), bottom_ct = (0,0,-0.16), top_ct = (0,0,0.16)):
    cylinder_out = Cylinder(Pnt(bottom_ct[0],bottom_ct[1],bottom_ct[2]), Pnt(top_ct[0],top_ct[1],top_ct[2]), r_circ_out).bc('Ob_cyl_out')
    cylinder_in = Cylinder(Pnt(bottom_ct[0],bottom_ct[1],bottom_ct[2]), Pnt(top_ct[0],top_ct[1],top_ct[2]), r_circ_in).bc('Ib_cyl_out')
    cube_cut = OrthoBrick( Pnt(min_co[0],min_co[1],bottom_ct[2]), Pnt(max_co[0],max_co[1],top_ct[2])).bc('disc_out') #此处cube_cut的作用是将无穷长度的圆柱进行截断
    solid = cylinder_out*cube_cut-cylinder_in*cube_cut
    geo = CSGeometry()
    geo.Add (solid.mat("out_space"))
    geomesh = geo.GenerateMesh(maxh=msize)
    mesh = ngsolve.Mesh(geomesh)
    Draw(mesh, height = '3vh')
    return mesh
def MeshCouple3(mesh_in, mesh_out, h, r_in_cylinder = 0.11, h_in_cylinder = 0.32):

    '''
    mesh_in 边界标签 'rotator_in', 'cyl_in', 'disc_in'
    mesh_out 边界标签 'Ob_cyl_out', 'Ib_cyl_out', 'disc_out'
    '''
    Coords_in = np.array([v.point for v in mesh_in.vertices])
    BNDDir_in = Search_BND(mesh_in)
    Coords_out = np.array([v.point for v in mesh_out.vertices])
    BNDDir_out = Search_BND(mesh_out)
    Co_inRO_V_List = Coords_in[BNDDir_in['rotator_in'].BND_V_list] #内部区域旋转结构体边界节点坐标
    inDISC_V_List = list(set(BNDDir_in['disc_in'].BND_V_list) - set(BNDDir_in['cyl_in'].BND_V_list)) #内部区域上下圆盘除去圆盘边界的节点
    Co_inDISC_V_List = Coords_in[inDISC_V_List] #内部区域上下圆盘除去圆盘边界的节点坐标
    Co_inCY_V_List = Coords_in[BNDDir_in['cyl_in'].BND_V_list] # 内部区域圆柱曲面节点坐标


    Co_outOBCY_V_List = Coords_out[BNDDir_out['Ob_cyl_out'].BND_V_list]   
    outDISC_V_List = list(set(BNDDir_out['disc_out'].BND_V_list) - set(BNDDir_out['Ob_cyl_out'].BND_V_list) - set(BNDDir_out['Ib_cyl_out'].BND_V_list)) #外部区域边界除去上下圆盘边界的节点
    Co_outDISC_V_List = Coords_out[outDISC_V_List] #外部区域边界除去上下圆盘边界的节点坐标

    '''
    内部圆柱形区域的高度，体现在坐标为，
    圆柱上下界分别为 -h_in_cylinder/2, h_in_cylinder/2
    内部圆柱的半径 r_in_cylinder，用来寻找圆柱侧面节点
    '''

    cylinder_Vnum = len(Co_inCY_V_List) #整个圆柱侧面的节点数目，包含上下圆周上的节点
    top_circumference_Vnum = 0 #上圆周上的节点数目，与cylinder_Vnum配合，可以大致确定节点的层数
    for ii in range(len(Co_inCY_V_List)):
        if abs(Co_inCY_V_List[ii][0]**2 + Co_inCY_V_List[ii][1]**2 - r_in_cylinder**2)< 1e-12 and abs(Co_inCY_V_List[ii][2] - h_in_cylinder/2) < 1e-14:
                top_circumference_Vnum += 1
    layer_num = round(cylinder_Vnum/top_circumference_Vnum) #确定节点的层数
    r = r_in_cylinder + h   #人工边界层所在的半径
    #为了在圆柱面上生成三角形，先构造交叉角度
    N_Circ = top_circumference_Vnum #单层节点数目
    theta_list = np.array([ [np.cos(theta), np.sin(theta)] for theta in np.linspace(0,2*np.pi,N_Circ+1)[:-1]])
    #给交叉角度增添上半径，生成二维坐标
    Co_inAI_V_2DList =  (r-h) * theta_list
    Co_AI_V_2DList =  r * theta_list
    Co_outAI_V_2DList =  (r+h) * theta_list
    #内圆柱曲面AI边界节点标号，有上下边界线节点
    Co_inAI_V_List = []
    #圆柱曲面AI边界节点标号，有上下边界线节点
    Co_AI_V_List = []
    #外圆柱曲面AI边界节点标号，有上下边界线节点
    Co_outAI_V_List = []
    # -h_in_cylinder/2 为圆柱下界, h_in_cylinder/2 为圆柱上界
    delta_h = h_in_cylinder/(layer_num - 1) #节点层之间的距离
    for ii in range(layer_num):
        Co_inAI_V_List += list(np.hstack((Co_inAI_V_2DList, (-h_in_cylinder/2 + ii*delta_h) * np.ones(len(Co_inAI_V_2DList)).reshape(-1,1))))
        Co_AI_V_List += list(np.hstack((Co_AI_V_2DList, (-h_in_cylinder/2 + ii*delta_h) * np.ones(len(Co_AI_V_2DList)).reshape(-1,1))))
        Co_outAI_V_List += list(np.hstack((Co_outAI_V_2DList, (-h_in_cylinder/2 + ii*delta_h) * np.ones(len(Co_outAI_V_2DList)).reshape(-1,1))))
    def GetInd(Coord_Indice,ind): # 获取Coord_Indice中属于编号ind的节点的index
        all_indices = [index for index, value in enumerate(Coord_Indice) if value in ind]
        return all_indices
    mesh_in_cylinder = Mesh(dim=3)
    mesh_out_cylinder = Mesh(dim=3)
    pnums_in,pnums_out  = [],[]
    #主要思路为生成边界网格，进而利用NGsolve内置函数对区域内部打网格
    #生成边界网格时由于与边界面元的节点顺序有关，所以此时对每个边界将三维坐标转为二维坐标
    #进行二维的Delaunay，进而得到具有固定节点顺序的边界面元
    InFace_Co_List = [Co_inRO_V_List, Co_inDISC_V_List, Co_inAI_V_List]
    InFace_Co_Indice =  [0 for ii in range(len(Co_inRO_V_List))] \
                        + [1 for ii in range(len(Co_inDISC_V_List))] \
                        + [2 for ii in range(len(Co_inAI_V_List))]
    #所有外部区域边界节点坐标
    InFace_Coord = np.vstack(InFace_Co_List)
    fd_in1 = mesh_in_cylinder.Add (FaceDescriptor(bc= 1,domin=1, domout=0,surfnr=1))
    fd_in2 = mesh_in_cylinder.Add (FaceDescriptor(bc= 2,domin=1, domout=0,surfnr=2))
    fd_in3 = mesh_in_cylinder.Add (FaceDescriptor(bc= 3,domin=1, domout=0,surfnr=3))
    fd_in4 = mesh_in_cylinder.Add (FaceDescriptor(bc= 4,domin=1, domout=0,surfnr=4))

    pmap_in = {}
    for el in BNDDir_in['rotator_in'].BND_FV_list:
        for ii in el:
            if (ii not in pmap_in):
                v = mesh_in.vertices[ii].point
                pmap_in[ii] = mesh_in_cylinder.Add(MeshPoint(netgen.meshing.Pnt(*v)))
                pnums_in.append(pmap_in[ii])
    for el in BNDDir_in['rotator_in'].BND_FV_list:
        mesh_in_cylinder.Add (Element2D (fd_in3, [pmap_in[v] for v in el]))
    #所有内部圆柱区域边界节点索引
    Face_in = GetInd(InFace_Co_Indice,[1,2])
    DISK_bottom,DISK_top = [],[]
    pmap_bottom,pmap_top = {},{}
    bottom, top = 0,0
    for ii in Face_in:
        #如果遍历过程中，全区域中第118个单元为第一个下侧单元，则有pmap_bottom = {'0':118},
        #为下圆盘子区域的第一个节点索引在全边界的节点索引位置的映射字典
        #同时对于下圆盘区域，只保存x,y坐标，以便后续进行二维Delaunay
        #其他区域的逻辑相同
        if abs(InFace_Coord[ii,2] - (-h_in_cylinder/2)) < 10e-14:
            DISK_bottom.append([InFace_Coord[ii,0], InFace_Coord[ii,1]])
            pmap_bottom[bottom] = ii
            bottom += 1
        if abs(InFace_Coord[ii,2] - h_in_cylinder/2) < 10e-14:
            DISK_top.append([InFace_Coord[ii,0], InFace_Coord[ii,1]])
            pmap_top[top] = ii
            top += 1
    tri_DISK_bottom = Delaunay(DISK_bottom)
    tri_DISK_top = Delaunay(DISK_top)
    InFace_Coord_lack = np.vstack([Co_inDISC_V_List, Co_inAI_V_List])
    #在mesh_in_cylinder中添加外部边界节点信息
    for ii,v in enumerate(InFace_Coord_lack):
        pnums_in.append(mesh_in_cylinder.Add(MeshPoint(netgen.meshing.Pnt(*v))))
    for tri_single in tri_DISK_bottom.simplices:
        mesh_in_cylinder.Add(Element2D(fd_in1,[pnums_in[pmap_bottom[ii]] for ii in tri_single[::-1]]))
    for tri_single in tri_DISK_top.simplices:
        mesh_in_cylinder.Add(Element2D(fd_in4,[pnums_in[pmap_top[ii]] for ii in tri_single]))
    tri_bnd_in = []
    N1 = len(Co_inRO_V_List) + len(Co_inDISC_V_List)
    for ii in range(layer_num-1): 
        shift = 0  #位移个数
        length = top_circumference_Vnum #单层节点个数
        '''
            内部区域剖分
        '''  
        # A B C D为内部圆柱面上的四顶点
        A = list(range(N1+(ii+1)*N_Circ, N1+(ii+2)*N_Circ))
        A = np.array(A[shift:length] + A[0:shift]).reshape(-1,1)

        B = np.array(range(N1+ii*N_Circ, N1+(ii+1)*N_Circ)).reshape(-1,1)

        C = list(range(N1+ii*N_Circ, N1+(ii+1)*N_Circ))
        C = np.array(C[1:length] + C[0:1]).reshape(-1,1)

        D = list(range(N1+(ii+1)*N_Circ, N1+(ii+2)*N_Circ))
        D = np.array(D[shift+1:length] + D[0:shift+1]).reshape(-1,1)

        tri_bnd_in += list(np.hstack((A,B,C))) #内层面相关单元
        tri_bnd_in += list(np.hstack((A,C,D))) #内层面相关单元
    for el in tri_bnd_in:
        mesh_in_cylinder.Add (Element2D (fd_in2, [pnums_in[ii] for ii in el]))
    mesh_in_cylinder.GenerateVolumeMesh()
    mesh_in_cylinder.SetBCName(0,"InZmin")
    mesh_in_cylinder.SetBCName(1,"InCY")
    mesh_in_cylinder.SetBCName(2,"InRO")
    mesh_in_cylinder.SetBCName(3,"InZmax")
    mesh1 = ngsolve.Mesh(mesh_in_cylinder)



    #外部网格
    fd_out1 = mesh_out_cylinder.Add (FaceDescriptor(bc= 1,domin=1, domout=0,surfnr=1))
    fd_out2 = mesh_out_cylinder.Add (FaceDescriptor(bc= 2,domin=1, domout=0,surfnr=2))
    fd_out3 = mesh_out_cylinder.Add (FaceDescriptor(bc= 3,domin=1, domout=0,surfnr=3))
    fd_out4 = mesh_out_cylinder.Add (FaceDescriptor(bc= 4,domin=1, domout=0,surfnr=4))
    for v in Co_outAI_V_List:
        pnums_out.append(mesh_out_cylinder.Add(MeshPoint(netgen.meshing.Pnt(*v))))
        
    pmap_out = {}
    Co_outOBCY_V_NewList = []
    for el in BNDDir_out['Ob_cyl_out'].BND_FV_list:
        for ii in el:
            if (ii not in pmap_out):
                v = mesh_out.vertices[ii].point
                Co_outOBCY_V_NewList.append(list(v))
                pmap_out[ii] = mesh_out_cylinder.Add(MeshPoint(netgen.meshing.Pnt(*v)))
                pnums_out.append(pmap_out[ii])
    for el in BNDDir_out['Ob_cyl_out'].BND_FV_list:
        mesh_out_cylinder.Add (Element2D (fd_out1, [pmap_out[v] for v in el]))
    for v in Co_outDISC_V_List:
        pnums_out.append(mesh_out_cylinder.Add(MeshPoint(netgen.meshing.Pnt(*v))))
    Co_outOBCY_V_NewList = np.array(Co_outOBCY_V_NewList)
    #整个外部区域节点
    OutFace_Co_List = [Co_outAI_V_List, Co_outOBCY_V_NewList, Co_outDISC_V_List]

    OutFace_Co_Indice = [0 for ii in range(len(Co_outAI_V_List))] \
                        + [1 for ii in range(len(Co_outOBCY_V_NewList))] \
                        + [2 for ii in range(len(Co_outDISC_V_List))]
    #所有外部区域边界节点索引
    Face_out = GetInd(OutFace_Co_Indice,[0,1,2])
    #所有外部区域边界节点坐标
    OutFace_Coord = np.vstack(OutFace_Co_List)

    DISK_out_bottom,DISK_out_top = [],[]
    pmap_out_bottom,pmap_out_top = {},{}
    bottom_out,top_out = 0,0
    #遍历所有外部区域边界节点
    for ii in Face_out:
        #如果遍历过程中，全区域中第118个单元为第一个左侧单元，则有pmap_left = {'0':118},
        #为左子区域的第一个节点索引在全边界的节点索引位置的映射字典
        #同时对于左区域，只保存y,z坐标，以便后续进行二维Delaunay
        #其他区域的逻辑相同
        if abs(OutFace_Coord[ii,2] - (-h_in_cylinder/2)) < 10e-14:
            DISK_out_bottom.append([OutFace_Coord[ii,0], OutFace_Coord[ii,1]])
            pmap_out_bottom[bottom_out] = ii
            bottom_out += 1
        if abs(OutFace_Coord[ii,2] - h_in_cylinder/2) < 10e-14:
            DISK_out_top.append([OutFace_Coord[ii,0], OutFace_Coord[ii,1]])
            pmap_out_top[top_out] = ii
            top_out += 1
    tri_out_bottom = Delaunay(DISK_out_bottom)
    tri_out_top = Delaunay(DISK_out_top)

    #记录圆柱边界区域节点信息，防止在上下边界Delaunay时，生成的网格穿过中间圆柱空心区域
    CYFace = GetInd(OutFace_Co_Indice,[0])

    for tri_single in tri_out_bottom.simplices:
        tri_single_all = [pmap_out_bottom[ii] for ii in tri_single]
        if not set(tri_single_all).issubset(CYFace):
            mesh_out_cylinder.Add(Element2D(fd_out2,[pnums_out[pmap_out_bottom[ii]] for ii in tri_single[::-1]]))
    for tri_single in tri_out_top.simplices:
        tri_single_all = [pmap_out_top[ii] for ii in tri_single]
        if not set(tri_single_all).issubset(CYFace):
            mesh_out_cylinder.Add(Element2D(fd_out4,[pnums_out[pmap_out_top[ii]] for ii in tri_single]))

    tri_bnd_out = []
    for ii in range(layer_num-1): 
        shift = 0  #位移个数
        length = top_circumference_Vnum #单层节点个数
        '''
                外部区域剖分
        '''
        # A1 B1 C1 D1为外部圆柱面上的三顶点
        A = list(range((ii+1)*N_Circ, (ii+2)*N_Circ))
        A = np.array(A[shift:length] + A[0:shift]).reshape(-1,1)

        B = np.array(range(ii*N_Circ, (ii+1)*N_Circ)).reshape(-1,1)

        C = list(range(ii*N_Circ, (ii+1)*N_Circ))
        C = np.array(C[1:length] + C[0:1]).reshape(-1,1)

        D = list(range((ii+1)*N_Circ, (ii+2)*N_Circ))
        D = np.array(D[shift+1:length] + D[0:shift+1]).reshape(-1,1)
        #通过观察调整节点顺序
        tri_bnd_out += list(np.hstack((A,C,B))) 
        tri_bnd_out += list(np.hstack((A,D,C)))
    for el in tri_bnd_out:
        mesh_out_cylinder.Add (Element2D (fd_out3, [pnums_out[ii] for ii in el]))
    mesh_out_cylinder.GenerateVolumeMesh()
    mesh_out_cylinder.SetBCName(0,"OutOCY")
    mesh_out_cylinder.SetBCName(1,"OutZmin")
    mesh_out_cylinder.SetBCName(2,"OutICY")
    mesh_out_cylinder.SetBCName(3,"OutZmax")
    mesh2 = ngsolve.Mesh(mesh_out_cylinder)


    #1区域为内部区域，2区域为外部区域
    '''
    mesh1 边界标签 'InZmin','InCY','InRO','InZmax'
    mesh2 边界标签 'OutOCY','OutZmin','OutICY','OutZmax'
    '''
    Coords1 = np.array([v.point for v in mesh1.vertices])
    BNDDir1 = Search_BND(mesh1)
    Coords2 = np.array([v.point for v in mesh2.vertices])
    BNDDir2 = Search_BND(mesh2)

    All_Coords = list(Coords1) + list(Coords2) + Co_AI_V_List
    In_Coords = list(Coords1) + Co_AI_V_List
    Out_Coords = list(Coords2) + Co_AI_V_List
    All_Coords_Indice = [0 for ii in range(len(Coords1))]  \
                        + [1 for ii in range(len(Coords2))]  \
                        + [2 for ii in range(len(Co_AI_V_List))]
    # 内部AI界面节点起始位置
    N_inAI = len(Co_inRO_V_List) + len(Co_inDISC_V_List)
    # 由于先排内部区域节点，再排外部区域节点，所以外部区域节点索引+N_outAI，也为外部AI界面节点起始位置
    N_outAI = len(Coords1)
    # AI节点起始位置
    N_AI = len(Coords1) + len(Coords2)
    N_AI_in = len(Coords1)
    N_AI_out = len(Coords2)

    tri_allin_class1, tri_allin_class2_1, tri_allin_class2_2, tri_allin_class3 = [],[],[],[]
    tri_in_class1, tri_in_class2_1, tri_in_class2_2, tri_in_class3 = [],[],[],[]
    tri_allout_class1_1, tri_allout_class1_2, tri_allout_class2, tri_allout_class3 = [],[],[],[]
    tri_out_class1_1, tri_out_class1_2, tri_out_class2, tri_out_class3 = [],[],[],[]
    AIface_allin_bottom, AIface_allout_bottom, AIface_allin_top, AIface_allout_top = [],[],[],[]
    AIface_in_bottom, AIface_out_bottom, AIface_in_top, AIface_out_top = [],[],[],[]
    AIface_in, AIface_out = [],[]
    for ii in range(layer_num-1): 
        '''
            内部区域剖分
        '''  
        shift = 0  #位移个数
        length = top_circumference_Vnum #单层节点个数
        # 将其放置于内网格信息下
        # A2 B2 C2 D2为内部圆柱面上的三顶点
        A2 = list(range(N_inAI+(ii+1)*N_Circ, N_inAI+(ii+2)*N_Circ))
        A2 = np.array(A2[shift:length] + A2[0:shift]).reshape(-1,1)

        B2 = np.array(range(N_inAI+ii*N_Circ, N_inAI+(ii+1)*N_Circ)).reshape(-1,1)

        C2 = list(range(N_inAI+ii*N_Circ, N_inAI+(ii+1)*N_Circ))
        C2 = np.array(C2[1:length] + C2[0:1]).reshape(-1,1)

        D2 = list(range(N_inAI+(ii+1)*N_Circ, N_inAI+(ii+2)*N_Circ))
        D2 = np.array(D2[shift+1:length] + D2[0:shift+1]).reshape(-1,1)

        # A1 B1 C1 D1为人工圆柱面上的四顶点
        A1 = list(range(N_AI_in+(ii+1)*N_Circ, N_AI_in+(ii+2)*N_Circ))
        A1 = np.array(A1[shift:length] + A1[0:shift]).reshape(-1,1)

        B1 = np.array(range(N_AI_in+ii*N_Circ, N_AI_in+(ii+1)*N_Circ)).reshape(-1,1)

        C1 = list(range(N_AI_in+ii*N_Circ, N_AI_in+(ii+1)*N_Circ))
        C1 = np.array(C1[1:length] + C1[0:1]).reshape(-1,1)

        D1 = list(range(N_AI_in+(ii+1)*N_Circ, N_AI_in+(ii+2)*N_Circ))
        D1 = np.array(D1[shift+1:length] + D1[0:shift+1]).reshape(-1,1)

        tri_in_class1 += list(np.hstack((A1,A2,B2,C2))) #内层面相关单元
        tri_in_class1 += list(np.hstack((A1,A2,C2,D2))) #内层面相关单元

        tri_in_class2_1 += list(np.hstack((C2,C1,B1,A1))) #外层面相关单元
        tri_in_class2_2 += list(np.hstack((C2,C1,A1,D1))) #外层面相关单元

        tri_in_class3 += list(np.hstack((C2,A1,B1,B2))) #与内外层无关单元
        tri_in_class3 += list(np.hstack((A1,D2,C2,D1))) #与内外层无关单元

        AIface_in += list(np.hstack((A1,B1,C1)))
        AIface_in += list(np.hstack((A1,C1,D1)))
        if ii == 0:
            AIface_in_bottom += list(np.hstack((B1,B2,C2)))
            AIface_in_bottom += list(np.hstack((C2,C1,B1)))
        if ii == layer_num-2:
            AIface_in_top += list(np.hstack((A2,A1,D2)))
            AIface_in_top += list(np.hstack((D1,D2,A1)))
        # 将其放置于全区域网格信息下
        # A2 B2 C2 D2为内部圆柱面上的三顶点
        A2 = list(range(N_inAI+(ii+1)*N_Circ, N_inAI+(ii+2)*N_Circ))
        A2 = np.array(A2[shift:length] + A2[0:shift]).reshape(-1,1)

        B2 = np.array(range(N_inAI+ii*N_Circ, N_inAI+(ii+1)*N_Circ)).reshape(-1,1)

        C2 = list(range(N_inAI+ii*N_Circ, N_inAI+(ii+1)*N_Circ))
        C2 = np.array(C2[1:length] + C2[0:1]).reshape(-1,1)

        D2 = list(range(N_inAI+(ii+1)*N_Circ, N_inAI+(ii+2)*N_Circ))
        D2 = np.array(D2[shift+1:length] + D2[0:shift+1]).reshape(-1,1)

        # A1 B1 C1 D1为人工圆柱面上的四顶点
        A1 = list(range(N_AI+(ii+1)*N_Circ, N_AI+(ii+2)*N_Circ))
        A1 = np.array(A1[shift:length] + A1[0:shift]).reshape(-1,1)

        B1 = np.array(range(N_AI+ii*N_Circ, N_AI+(ii+1)*N_Circ)).reshape(-1,1)

        C1 = list(range(N_AI+ii*N_Circ, N_AI+(ii+1)*N_Circ))
        C1 = np.array(C1[1:length] + C1[0:1]).reshape(-1,1)

        D1 = list(range(N_AI+(ii+1)*N_Circ, N_AI+(ii+2)*N_Circ))
        D1 = np.array(D1[shift+1:length] + D1[0:shift+1]).reshape(-1,1)


        tri_allin_class1 += list(np.hstack((A1,A2,B2,C2))) #内层面相关单元
        tri_allin_class1 += list(np.hstack((A1,A2,C2,D2))) #内层面相关单元

        tri_allin_class2_1 += list(np.hstack((C2,C1,B1,A1))) #外层面相关单元
        tri_allin_class2_2 += list(np.hstack((C2,C1,A1,D1))) #外层面相关单元

        tri_allin_class3 += list(np.hstack((C2,A1,B1,B2))) #与内外层无关单元
        tri_allin_class3 += list(np.hstack((A1,D2,C2,D1))) #与内外层无关单元
        
        if ii == 0:
            AIface_allin_bottom += list(np.hstack((B1,B2,C2)))
            AIface_allin_bottom += list(np.hstack((C2,C1,B1)))
        if ii == layer_num-2:
            AIface_allin_top += list(np.hstack((A2,A1,D2)))
            AIface_allin_top += list(np.hstack((D1,D2,A1)))
        '''
                外部区域剖分
        '''
        # 将其放置于外区域网格信息下
        # A2 B2 C2 D2为人工圆柱面上的四顶点
        A2 = list(range(N_AI_out+(ii+1)*N_Circ, N_AI_out+(ii+2)*N_Circ))
        A2 = np.array(A2[shift:length] + A2[0:shift]).reshape(-1,1)

        B2 = np.array(range(N_AI_out+ii*N_Circ, N_AI_out+(ii+1)*N_Circ)).reshape(-1,1)

        C2 = list(range(N_AI_out+ii*N_Circ, N_AI_out+(ii+1)*N_Circ))
        C2 = np.array(C2[1:length] + C2[0:1]).reshape(-1,1)

        D2 = list(range(N_AI_out+(ii+1)*N_Circ, N_AI_out+(ii+2)*N_Circ))
        D2 = np.array(D2[shift+1:length] + D2[0:shift+1]).reshape(-1,1)

        # A1 B1 C1 D1为外部圆柱面上的三顶点
        A1 = list(range((ii+1)*N_Circ, (ii+2)*N_Circ))
        A1 = np.array(A1[shift:length] + A1[0:shift]).reshape(-1,1)

        B1 = np.array(range(ii*N_Circ, (ii+1)*N_Circ)).reshape(-1,1)

        C1 = list(range(ii*N_Circ, (ii+1)*N_Circ))
        C1 = np.array(C1[1:length] + C1[0:1]).reshape(-1,1)

        D1 = list(range((ii+1)*N_Circ, (ii+2)*N_Circ))
        D1 = np.array(D1[shift+1:length] + D1[0:shift+1]).reshape(-1,1)

        tri_out_class1_1 += list(np.hstack((A1,A2,B2,C2))) #内层面相关单元
        tri_out_class1_2 += list(np.hstack((A1,A2,C2,D2))) #内层面相关单元

        tri_out_class2 += list(np.hstack((C2,C1,B1,A1))) #外层面相关单元
        tri_out_class2 += list(np.hstack((C2,C1,A1,D1))) #外层面相关单元

        tri_out_class3 += list(np.hstack((C2,A1,B1,B2))) #与内外层无关单元
        tri_out_class3 += list(np.hstack((A1,D2,C2,D1))) #与内外层无关单元

        AIface_out += list(np.hstack((A2,C2,B2)))
        AIface_out += list(np.hstack((A2,D2,C2)))

        if ii == 0:
            AIface_out_bottom += list(np.hstack((B1,B2,C2)))
            AIface_out_bottom += list(np.hstack((C2,C1,B1)))
        if ii == layer_num-2:
            AIface_out_top += list(np.hstack((A2,A1,D2)))
            AIface_out_top += list(np.hstack((D1,D2,A1)))

        # 将其放置于全区域网格信息下
        # A2 B2 C2 D2为人工圆柱面上的四顶点
        A2 = list(range(N_AI+(ii+1)*N_Circ, N_AI+(ii+2)*N_Circ))
        A2 = np.array(A2[shift:length] + A2[0:shift]).reshape(-1,1)

        B2 = np.array(range(N_AI+ii*N_Circ, N_AI+(ii+1)*N_Circ)).reshape(-1,1)

        C2 = list(range(N_AI+ii*N_Circ, N_AI+(ii+1)*N_Circ))
        C2 = np.array(C2[1:length] + C2[0:1]).reshape(-1,1)

        D2 = list(range(N_AI+(ii+1)*N_Circ, N_AI+(ii+2)*N_Circ))
        D2 = np.array(D2[shift+1:length] + D2[0:shift+1]).reshape(-1,1)

        # A1 B1 C1 D1为外部圆柱面上的三顶点
        A1 = list(range(N_outAI+(ii+1)*N_Circ, N_outAI+(ii+2)*N_Circ))
        A1 = np.array(A1[shift:length] + A1[0:shift]).reshape(-1,1)

        B1 = np.array(range(N_outAI+ii*N_Circ, N_outAI+(ii+1)*N_Circ)).reshape(-1,1)

        C1 = list(range(N_outAI+ii*N_Circ, N_outAI+(ii+1)*N_Circ))
        C1 = np.array(C1[1:length] + C1[0:1]).reshape(-1,1)

        D1 = list(range(N_outAI+(ii+1)*N_Circ, N_outAI+(ii+2)*N_Circ))
        D1 = np.array(D1[shift+1:length] + D1[0:shift+1]).reshape(-1,1)

        tri_allout_class1_1 += list(np.hstack((A1,A2,B2,C2))) #内层面相关单元
        tri_allout_class1_2 += list(np.hstack((A1,A2,C2,D2))) #内层面相关单元

        tri_allout_class2 += list(np.hstack((C2,C1,B1,A1))) #外层面相关单元
        tri_allout_class2 += list(np.hstack((C2,C1,A1,D1))) #外层面相关单元

        tri_allout_class3 += list(np.hstack((C2,A1,B1,B2))) #与内外层无关单元
        tri_allout_class3 += list(np.hstack((A1,D2,C2,D1))) #与内外层无关单元
        if ii == 0:
            AIface_allout_bottom += list(np.hstack((B1,B2,C2)))
            AIface_allout_bottom += list(np.hstack((C2,C1,B1)))
        if ii == layer_num-2:
            AIface_allout_top += list(np.hstack((A2,A1,D2)))
            AIface_allout_top += list(np.hstack((D1,D2,A1)))
    # 单元添加顺序与fes.Elements(VOL)的遍历顺序有关，所以我们将所有与人工边界相关的
    # 单元添加至所有单元的末尾顺序为
    # tri_allin_class2_1, tri_allin_class2_2, tri_allout_class1_1, tri_allout_class1_2
    # 其分别为与人工边界相关的 内部单元类型1，内部单元类型2，外部单元类型1，外部单元类型2
    AI_tri_all1 = tri_allin_class2_1 + tri_allin_class2_2
    AI_tri_in1 = tri_in_class2_1 + tri_in_class2_2

    AI_tri_all2 = tri_allout_class1_1 + tri_allout_class1_2
    AI_tri_out1 = tri_out_class1_1 + tri_out_class1_2

    AI_tri_all3 = tri_allin_class1 + tri_allin_class3 
    AI_tri_in2 = tri_in_class1 + tri_in_class3 

    AI_tri_all4 = tri_allout_class2 + tri_allout_class3
    AI_tri_out2 = tri_out_class2 + tri_out_class3
    # 单类型三角形数目
    tri_num = top_circumference_Vnum * (layer_num-1)
    mesh_all = Mesh(dim=3)
    mesh_in_cyl = Mesh(dim=3)
    mesh_out_cyl = Mesh(dim=3)
    pnums = []
    p_in = []
    p_out = []
    for ii,v in enumerate(All_Coords):
        pnums.append(mesh_all.Add(MeshPoint(netgen.meshing.Pnt(*v))))
    for ii,v in enumerate(In_Coords):
        p_in.append(mesh_in_cyl.Add(MeshPoint(netgen.meshing.Pnt(*v))))
    for ii,v in enumerate(Out_Coords):
        p_out.append(mesh_out_cyl.Add(MeshPoint(netgen.meshing.Pnt(*v))))
    Int_ind = GetInd(All_Coords_Indice, [0,2])
    idx_dom1 = mesh_all.AddRegion("mat_int", dim=3)
    idx_dom2 = mesh_all.AddRegion("mat_ext", dim=3)
    idx_domin =  mesh_in_cyl.AddRegion("mat_int", dim=3)
    idx_domout =  mesh_out_cyl.AddRegion("mat_out", dim=3)

    #填充人工边界+-h处的四面体单元
    for tri_single in AI_tri_all1:
        mesh_all.Add(Element3D(idx_dom1,[pnums[ii] for ii in tri_single]))
    for tri_single in AI_tri_in1:
        mesh_in_cyl.Add(Element3D(idx_domin,[p_in[ii] for ii in tri_single]))


    for tri_single in AI_tri_all2:
        mesh_all.Add(Element3D(idx_dom2,[pnums[ii] for ii in tri_single]))
    for tri_single in AI_tri_out1:
        mesh_out_cyl.Add(Element3D(idx_domout,[p_out[ii] for ii in tri_single])) 


    for tri_single in AI_tri_all3:
        mesh_all.Add(Element3D(idx_dom1,[pnums[ii] for ii in tri_single]))
    for tri_single in AI_tri_in2:
        mesh_in_cyl.Add(Element3D(idx_domin,[p_in[ii] for ii in tri_single]))

        
    for tri_single in AI_tri_all4:
        mesh_all.Add(Element3D(idx_dom2,[pnums[ii] for ii in tri_single]))
    for tri_single in AI_tri_out2:
        mesh_out_cyl.Add(Element3D(idx_domout,[p_out[ii] for ii in tri_single]))

    #内部区域单元直接添加至整体剖分中
    for el in mesh1.Elements(VOL):
        mesh_all.Add(Element3D(idx_dom1,[pnums[v.nr] for v in el.vertices]))
        mesh_in_cyl.Add(Element3D(idx_domin,[p_in[v.nr] for v in el.vertices]))

    #外部区域单元添加至整体剖分中，由于节点数后移，总体索引+N_outAI
    for el in mesh2.Elements(VOL):
        mesh_all.Add(Element3D(idx_dom2,[pnums[v.nr+N_outAI] for v in el.vertices]))
        mesh_out_cyl.Add(Element3D(idx_domout,[p_out[v.nr] for v in el.vertices]))
    '''
    下面生成表面单元
    '''
    '''
    mesh1 边界标签 'InZmin','InCY','InRO','InZmax'
    mesh2 边界标签 'OutOCY','OutZmin','OutICY','OutZmax'
    '''
    BD_RO = mesh_all.AddRegion("RO", dim=2)
    BD_CY = mesh_all.AddRegion("CY", dim=2)
    # BD_ODISC = mesh_all.AddRegion("ODISC", dim=2)
    # BD_IDISC = mesh_all.AddRegion("IDISC", dim=2)
    BD_OZmin = mesh_all.AddRegion("OZmin", dim=2)
    BD_IZmin = mesh_all.AddRegion("IZmin", dim=2)
    BD_OZmax = mesh_all.AddRegion("OZmax", dim=2)
    BD_IZmax = mesh_all.AddRegion("IZmax", dim=2)
    

    BD_in_RO = mesh_in_cyl.AddRegion("InRO", dim=2)
    BD_in_CY = mesh_in_cyl.AddRegion("InCY", dim=2)
    # BD_in_DISC = mesh_in_cyl.AddRegion("InDISC", dim=2)
    BD_in_Zmin = mesh_in_cyl.AddRegion("InZmin", dim=2)
    BD_in_Zmax = mesh_in_cyl.AddRegion("InZmax", dim=2)
    

    BD_out_OCY = mesh_out_cyl.AddRegion("OutOCY", dim=2)
    BD_out_ICY = mesh_out_cyl.AddRegion("OutICY", dim=2)
    # BD_out_DISC = mesh_out_cyl.AddRegion("OutDISC", dim=2)
    BD_out_Zmin = mesh_out_cyl.AddRegion("OutZmin", dim=2)
    BD_out_Zmax = mesh_out_cyl.AddRegion("OutZmax", dim=2)

    for el in BNDDir1['InRO'].BND_FV_list:
        mesh_all.Add (Element2D (BD_RO, [pnums[v] for v in el]))
        mesh_in_cyl.Add (Element2D (BD_in_RO, [p_in[v] for v in el]))

    for el in BNDDir1['InZmin'].BND_FV_list:
        mesh_all.Add (Element2D (BD_IZmin, [pnums[v] for v in el]))
        mesh_in_cyl.Add (Element2D (BD_in_Zmin, [p_in[v] for v in el]))
        
    for el in BNDDir1['InZmax'].BND_FV_list:
        mesh_all.Add (Element2D (BD_IZmax, [pnums[v] for v in el]))
        mesh_in_cyl.Add (Element2D (BD_in_Zmax, [p_in[v] for v in el]))
        
        
        

    for el in BNDDir2['OutOCY'].BND_FV_list:
        mesh_all.Add (Element2D (BD_CY, [pnums[v+N_outAI] for v in el]))
        mesh_out_cyl.Add (Element2D (BD_out_OCY, [p_out[v] for v in el]))

    for el in BNDDir2['OutZmin'].BND_FV_list:
        mesh_all.Add (Element2D (BD_OZmin, [pnums[v+N_outAI] for v in el]))
        mesh_out_cyl.Add (Element2D (BD_out_Zmin, [p_out[v] for v in el]))
    
    for el in BNDDir2['OutZmax'].BND_FV_list:
        mesh_all.Add (Element2D (BD_OZmax, [pnums[v+N_outAI] for v in el]))
        mesh_out_cyl.Add (Element2D (BD_out_Zmax, [p_out[v] for v in el]))
        

    for tri_single in AIface_allin_bottom:
        mesh_all.Add(Element2D(BD_IZmin,[pnums[ii] for ii in tri_single]))
    for tri_single in AIface_allin_top:
        mesh_all.Add(Element2D(BD_IZmax,[pnums[ii] for ii in tri_single]))

    for tri_single in AIface_in_bottom:
        mesh_in_cyl.Add(Element2D(BD_in_Zmin,[p_in[ii] for ii in tri_single]))
    for tri_single in AIface_in_top:
        mesh_in_cyl.Add(Element2D(BD_in_Zmax,[p_in[ii] for ii in tri_single]))

    for tri_single in AIface_allout_bottom:
        mesh_all.Add(Element2D(BD_OZmin,[pnums[ii] for ii in tri_single]))
    for tri_single in AIface_allout_top:
        mesh_all.Add(Element2D(BD_OZmax,[pnums[ii] for ii in tri_single]))

    for tri_single in AIface_out_bottom:
        mesh_out_cyl.Add(Element2D(BD_out_Zmin,[p_out[ii] for ii in tri_single]))
    for tri_single in AIface_out_top:
        mesh_out_cyl.Add(Element2D(BD_out_Zmax,[p_out[ii] for ii in tri_single]))

    for tri_single in AIface_in:
        mesh_in_cyl.Add(Element2D(BD_in_CY,[p_in[ii] for ii in tri_single]))
    for tri_single in AIface_out:
        mesh_out_cyl.Add(Element2D(BD_out_ICY,[p_out[ii] for ii in tri_single]))
    mesh_ALL = ngsolve.Mesh(mesh_all)
    mesh_In = ngsolve.Mesh(mesh_in_cyl)
    mesh_Out = ngsolve.Mesh(mesh_out_cyl)
    '''
    mesh_All 的边界标签为'RO','CY','OZmin','IZmin','OZmax','IZmax'
    mesh_In  的边界标签为'InRO','InCY','InZmin','InZmax'
    mesh_Out  的边界标签为'OutOCY','OutICY','OutZmin','OutZmax'
    '''
    Draw(mesh_ALL, height = '3vh')
    Draw(mesh_In, height = '3vh')
    Draw(mesh_Out, height = '3vh')
    layernum_el = layer_num-1
    elnum_layer = top_circumference_Vnum
    return mesh_ALL, mesh_In, mesh_Out, N_Circ, tri_num, layernum_el, elnum_layer, Int_ind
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
def generate_Gauss_formula(vertice_left, vertice_right, Gauss_type):
    '''
        Generate Guass points and weights of Gauss quarature rule on interval [x_l, x_r]. 
        
        For Gauss_type k, algebraic accuracy is 2k-1.
    '''
    h = vertice_right - vertice_left
    ctr = (vertice_right + vertice_left)/2
    
    if Gauss_type == 1:
        Gauss_weight_normal = np.array([2])
        Gauss_point_normal  = np.array([0])

    elif Gauss_type == 2:
        Gauss_weight_normal = np.array([1, 1])
        Gauss_point_normal  = np.array([-0.57735026918962576450914878050195745564760175127012656, 
                                        0.57735026918962576450914878050195745564760175127012656])

    elif Gauss_type == 3:
        Gauss_weight_normal = np.array([0.555555555555555555555555555555555555555555555555555556, 
                                        0.8888888888888888888888888888888888888888888888888888889, 
                                        0.55555555555555555555555555555555555555555555555555556])
        Gauss_point_normal  = np.array([-0.77459666924148337703585307995647992216658434105831767, 0, 
                                        0.77459666924148337703585307995647992216658434105831767])

    elif Gauss_type == 4:
        Gauss_point_normal  = np.array([-0.8611363116, -0.3399810436, 0.3399810436, 0.8611363116])
        Gauss_weight_normal = np.array([ 0.3478548461,  0.6521451549, 0.6521451549, 0.3478548461])

    elif Gauss_type == 6:
        Gauss_point_normal  = np.array([-0.9324695142, -0.6612093865, -0.2386191761, 0.2386191761,\
                              0.6612093865,  0.9324695142])
        Gauss_weight_normal = np.array([ 0.1713244924,  0.3607615730,  0.4679139346, 0.4679139346,\
                              0.3607615730,  0.1713244924])
    else: raise Exception('No such Gauss formula')
        
    Gauss_point = Gauss_point_normal*h/2 + ctr
    Gauss_weight = Gauss_weight_normal*h/2
        
    return  Gauss_point, Gauss_weight

ngmesh = ReadGmsh("ship2.msh")
mesh_ro = ngsolve.Mesh(ngmesh) #Netgen mesh的NGSolve接口，将数据变为 Ngsolve mesh
# Draw(mesh_ro)
h = 0.008 #空间步长

mesh_in = RotatoInCylinder3(msize = h, mesh_ro = mesh_ro)

mesh_out = CylinderInCylinder3(msize=h, r_circ_in=0.11+2*h)
mesh_ALL, mesh_In, mesh_Out, N_Circ, tri_num, layernum_el, elnum_layer, Int_ind = MeshCouple3(mesh_in, mesh_out, h, r_in_cylinder = 0.11, h_in_cylinder = 0.32)

'''
mesh_All 的边界标签为'RO','CY','OZmin','IZmin','OZmax','IZmax'
'''
tau = Parameter(0) # 时间步长
mu = 0.001 # 方程参数mu
omega = 0
T = 10 # 时间终止时刻
f1,f2,f3 = 0,0,0
RhsFunc1 = CF((f1,f2,f3))  # 方程右端源项
RhsFunc2 = CF(0)  # 方程右端源项
RhsFunc3 = CF(0)  # 方程右端源项
exactux, exactuy, exactuz = -omega*y, omega*x, 0 # 解的初值
# RhsFunc = CF((0,0,0))  # 方程右端源项
# T = 0.4 # 时间终止时刻
# exactux, exactuy, exactuz = 0*x, 0*y, 0*z # 解的初值
pvdsave = True # 储存vtu文件
theta0 = np.pi*2/N_Circ # 每个方形单元所占的圆弧长度

# 分别定义内部区域的有限元空间以及外部区域的速度有限元空间, 并使用Compress改善内存使用
Vfes_int = Compress(VectorH1(mesh_ALL, definedon="mat_int", order=2, dirichlet="RO|IZmin"))
Vfes_ext = Compress(VectorH1(mesh_ALL, definedon="mat_ext", order=2, dirichlet="CY|OZmin"))
# 内外区域有限元空间合并
Vfes_all = Vfes_int * Vfes_ext
#向量空集的总自由度，先排U再排p，所以要记录
num_Vdof = Vfes_all.ndof
# 生成AI边界附近单元的信息
# el_AIin1_Vinf, el_AIin2_Vinf为内部两类单元信息
# el_AIout1_Vinf, el_AIout2_Vinf为外部两类单元信息
el_Vinf = list(Vfes_all.Elements(VOL))
el_AIin1_Vinf = el_Vinf[0:tri_num]
el_AIin2_Vinf = el_Vinf[tri_num:2*tri_num]
el_AIout1_Vinf = el_Vinf[2*tri_num:3*tri_num]
el_AIout2_Vinf = el_Vinf[3*tri_num:4*tri_num]
AIel_Vinf = {'IN1': el_AIin1_Vinf, 'IN2': el_AIin2_Vinf, 'OUT1': el_AIout1_Vinf, 'OUT2': el_AIout2_Vinf}

# 速度函数
U_n = GridFunction(Vfes_all)

Vzfes_int = Compress(H1(mesh_ALL, definedon="mat_int", order=2))
Vzfes_ext = Compress(H1(mesh_ALL, definedon="mat_ext", order=2))
Vzfes_all = Vzfes_int * Vzfes_ext
Uz_n = GridFunction(Vzfes_all)

# 有限元空间类型，用来表示标量有限元空间，后面用来表示lambda和mu
# Cspace = NumberSpace(mesh_ALL)
    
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
Ori_CoordsInt = copy.deepcopy(CoordsInt[Int_ind,:])

# 网格变换函数
w = GridFunction(V_Deform)

# 分别定义内部区域的有限元空间以及外部区域的压力有限元空间
pfes_int = Compress(H1(mesh_ALL, definedon="mat_int", order=1))
pfes_ext = Compress(H1(mesh_ALL, definedon="mat_ext", order=1))
# 全局压力空间
pfes_all = pfes_int * pfes_ext

# 生成AI边界附近单元的信息
# el_AIin1_pinf, el_AIin2_pinf为内部两类单元信息
# el_AIout1_pinf, el_AIout2_pinf为外部两类单元信息
el_pinf = list(pfes_all.Elements(VOL))
el_AIin1_pinf = el_pinf[0:tri_num]
el_AIin2_pinf = el_pinf[tri_num:2*tri_num]
el_AIout1_pinf = el_pinf[2*tri_num:3*tri_num]
el_AIout2_pinf = el_pinf[3*tri_num:4*tri_num]
AIel_pinf = {'IN1': el_AIin1_pinf, 'IN2': el_AIin2_pinf, 'OUT1': el_AIout1_pinf, 'OUT2': el_AIout2_pinf}

fes = Vfes_all*pfes_all

# 速度，压力的检验函数空间和试探函数空间
all_dof = fes.ndof
print(all_dof)
u_I,u_O,p_I,p_O = fes.TrialFunction()
v_I,v_O,q_I,q_O = fes.TestFunction()

# 压力空间在全计算区域积分为0所对应的双线性形式
# B_Ctrial_q = BilinearForm(fes)
# B_Ctest_p = BilinearForm(fes)
# B_Ctrial_q +=  (C_trial*q_I + C_trial*q_O)*dx 
# B_Ctest_p +=  (-C_test*p_I - C_test*p_O)*dx 

# 边界处积分
B_Buv = BilinearForm(fes, check_unused=False)
B_Buv += 1/2*(InnerProduct(Uz_n.components[0]*u_I,v_I))*ds(definedon=mesh_ALL.Boundaries("IZmax"))
B_Buv += 1/2*(InnerProduct(Uz_n.components[1]*u_O,v_O))*ds(definedon=mesh_ALL.Boundaries("OZmax"))
#1/2tau(u,v)_mat_int
B_uv = BilinearForm(fes)
B_uv += 1/(2*tau)*(InnerProduct(u_I,v_I)) * dx


B_uv_2 = BilinearForm(fes)
#1/2tau(u,v)_mat_int
B_uv_2 += 1/(2*tau)*(InnerProduct(u_I,v_I)) * dx
# 2*mu*(Du,Dv)
B_uv_2 += 1/2*mu*(InnerProduct(grad(u_I)+grad(u_I).trans,grad(v_I)+grad(v_I).trans) +
                  InnerProduct(grad(u_O)+grad(u_O).trans,grad(v_O)+grad(v_O).trans)) * dx
# b(u;u,v)
B_uv_2 += 1/2*(InnerProduct(grad(u_I)*(U_n.components[0]-w),v_I)
              -InnerProduct(grad(v_I)*(U_n.components[0]-w),u_I)
              +InnerProduct(grad(u_O)*U_n.components[1],v_O)
              -InnerProduct(grad(v_O)*U_n.components[1],u_O))*dx
# 1/tau (u,v)_mat_out
B_uv_2 += 1/tau*(InnerProduct(u_O,v_O)) * dx


# 计算与前一层数值解相关的项
# 1/tau (u^(n),v)
Rhs_u_old = LinearForm(fes)
Rhs_u_old += 1/tau*(InnerProduct(U_n.components[0],v_I)+
                    InnerProduct(U_n.components[1],v_O)) * dx

# 源项
Rhs_F = LinearForm(fes)
Rhs_F += (InnerProduct(RhsFunc1,v_I)+InnerProduct(RhsFunc1,v_O)+InnerProduct(RhsFunc2,q_I)+InnerProduct(RhsFunc2,q_O)) * dx

#(divV,p)  (divU,q)
B_uq = BilinearForm(fes)
B_vp = BilinearForm(fes)
B_uq += (div(u_I)*q_I + div(u_O)*q_O)*dx
B_vp += (-div(v_I)*p_I - div(v_O)*p_O)*dx

Ntset = 400 # 时间层数目
t_old = 0 # 前时间层时刻
dt = T/Ntset # 时间步长
tau.Set(dt) # 将步长设置给tau

if cylinder_backend != 'legacy':
    cylindrical_volume = VolumeForms(fes, Vfes_all, pfes_all, None, U_n, w,
        tau, mu, RhsFunc1, RhsFunc2, CF(0), backend='blocks')
    B_uv = cylindrical_volume.mass
    B_uv_2 = cylindrical_volume.momentum
    B_vp, B_uq = cylindrical_volume.gradient, cylindrical_volume.divergence
    Rhs_u_old, Rhs_F = cylindrical_volume.old_rhs, cylindrical_volume.source_rhs
    u_i, u_o = Vfes_all.TrialFunction()
    v_i, v_o = Vfes_all.TestFunction()
    B_Buv = BilinearForm(Vfes_all, check_unused=False)
    B_Buv += .5*InnerProduct(Uz_n.components[0]*u_i, v_i)*ds(definedon=mesh_ALL.Boundaries("IZmax"))
    B_Buv += .5*InnerProduct(Uz_n.components[1]*u_o, v_o)*ds(definedon=mesh_ALL.Boundaries("OZmax"))

cylinder_solver = LinearSolverContext(mesh_ALL, [Vfes_int, Vfes_ext],
    [pfes_int, pfes_ext], dt, mu)

mesh_ALL.UnsetDeformation() #初始化网格，消除形变

# 速度U的初值
U_n.components[0].Set(CF((0,0,0.4/0.14**2*(0.14**2 - x**2 - y**2))),definedon=mesh_ALL.Boundaries('IZmin'))
U_n.components[1].Set(CF((0,0,0.4/0.14**2*(0.14**2 - x**2 - y**2))),definedon=mesh_ALL.Boundaries('OZmin'))

# 定义旋转角速度以及旋转的角度累加
theta_old = 0
# 后面用来定义速度u以及p的Dirichlet边界条件
gfu = GridFunction(fes)
gfu1 = GridFunction(fes)
gfu2 = GridFunction(fes)
num = GridFunction(fes)
# gfu.components[0].Set(CF((-omega*y,omega*x,0)),BND)
# gfu.components[1].Set(CF((-omega*y,omega*x,0)),BND)

# 速度u以及压力p的可视化
# '''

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
######################################################################################################################
# AI半径
r = 0.11+h
# 上下边界
z_bottom = -0.16
z_top = 0.16
#旋转结构体密度
rho = 5
# 惯性矩 6.561252105620207e-07为积分结果
# I_solid = (2*np.pi*(r**4)/4*0.16 - Integrate((x**2+y**2),mesh_In))*rho
I_solid = 6.561252105620207e-07*rho
# z方向单元高度 layernum_el为z方向单元个数 
H_z = (z_top-z_bottom)/layernum_el
if cylinder_backend != 'legacy':
    cylinder = LayeredCylinderAssembly(elnum_layer, layernum_el, theta0,
        H_z, num_Vdof, fes.ndof, configured_threads())
# Gauss节点数
Gauss_num = 4
########################################################################################################################
# xy平面上积分节点信息(全局), multiple倍的单元数作为横向xy面上积分节点数
multiple = 10
# 相邻积分节点之间和弧度差
integral_theta0 = 2*np.pi/((multiple*N_Circ))
# 生成xy面上的积分节点
integral_theta_list = np.array([ [np.cos(theta), np.sin(theta)] for theta in np.linspace(0,2*np.pi,(multiple*N_Circ)+1)[:-1]])
integral_point_xy =  r * integral_theta_list
# 权重
w_xy = 2*np.pi*r/(multiple*N_Circ)
# z方向高斯求积节点及权重
integral_point_z, w_z = generate_Gauss_formula(vertice_left=0, vertice_right=H_z, Gauss_type=Gauss_num)

# 简化书写(参见ipad推导)
h1 = r*cos(theta0/2)
h2 = r*sin(theta0/2)

# 外部单元参考三角形具有贡献度节点
# 即未旋转情况下，第一组两类单元对积分节点的贡献度
IP_element1_out = []
IP_element2_out = []

for jj in integral_point_z:
    element1 = []
    element2 = []
    #############################################################
    theta_division = math.atan(( -2*h2/H_z*jj+h2 ) / h1) + theta0/2
    for ii in range(multiple):
        if 0 <= ii*integral_theta0 and theta_division > ii*integral_theta0:
            element1.append(ii)
        if theta_division <= ii*integral_theta0 and theta0 > ii*integral_theta0:
            element2.append(ii)
    IP_element1_out.append(element1)
    IP_element2_out.append(element2)
# print(IP_element1_out)
# print(IP_element2_out)
step = 0
fName = '/Simulate/Ex9_Euler_Stage1_RO1_T_{}'.format(
        T).replace('.','_')
Base_Dir = '/data/home/boyangyu/MYprogram/Euler_pic{}'.format(fName)
# print(Base_Dir)

savefunc_obj1 = Vtk_out([T],[100],os.path.join(Base_Dir,'fig_in'))
savefunc_obj2 = Vtk_out([T],[100],os.path.join(Base_Dir,'fig_out'))

Fluid_Eng, Total_Eng, Omega, Theta, T_Set = [],[],[],[],[]
SetNumThreads(configured_threads())

Matuv_old = None
with TaskManager():
    while t_old < T and abs(T-t_old)>1e-10:
        start_all_time = time.time()
        t_old += dt
        step += 1
        print(step)
        # 在t=2之前, 角速度从0匀速提升至2，t=2之后角速度保持为2
        if t_old<(1+1e-8):
            omega = np.pi*t_old
        else:
            omega = np.pi
        # omega = 10*t_old
        theta_new = theta_old + omega*dt # analytic expression theta = ome*t**2/2

        #矩阵乘法
        #逆时针旋转theta，旋转矩阵为[[cos(theta), -sin(theta)], [sin(theta), cos(theta)]]@[[x],[y]]
        #也可以写为 [x,y]@[[cos(theta), sin(theta)], [-sin(theta), cos(theta)]], 此处减去一个单位矩阵，主要体现为新网格和原网格之间的节点距离差值
        #旧内网格与原内网格差
        old_coords_dif = Int_Coords@np.array([[np.cos(theta_old)-1, np.sin(theta_old),   0],
                                              [-np.sin(theta_old),  np.cos(theta_old)-1, 0],
                                              [0,                   0,                   0]])
        #.flatten('F')原数组按列优先排序
        # [[1 2]
        #  [3 4]
        #  [5 6]].flatten('F') = [1 3 5 2 4 6]
        deform_old.vec.data = BaseVector(old_coords_dif.flatten('F'))

        #新内网格与原内网格差
        new_coords_def = Int_Coords@np.array([[np.cos(theta_new)-1, np.sin(theta_new),   0],
                                              [-np.sin(theta_new),  np.cos(theta_new)-1, 0],
                                              [0,                   0,                   0]])
        deform_new.vec.data = BaseVector(new_coords_def.flatten('F'))
        Deform_Visual.vec.data = BaseVector(new_coords_def.flatten('F'))
        #新内网格的节点坐标
        new_pos = new_coords_def + Int_Coords
        #旋转速度(-y,x,0)
        ang_vel = new_pos@np.array([[0,1,0],[-1,0,0],[0,0,0]])*omega
        w.vec.data = BaseVector(ang_vel.flatten('F'))

        # 内部旋转后节点坐标
        CoordsInt[Int_ind,:] = Ori_CoordsInt@np.array([ [np.cos(theta_new),  np.sin(theta_new),   0],
                                                        [-np.sin(theta_new), np.cos(theta_new),   0],
                                                        [0,                   0,                  1]])

        #在前一层网格下生成装配列向量
        mesh_ALL.SetDeformation(deform_old)
        if cylinder_backend == 'legacy' or Matuv_old is None:
            B_uv.Assemble()
            Matuv_old = B_uv.mat.CreateMatrix()
        Rhs_u_old.Assemble()

        #在当前层网格下生成装配矩阵
        mesh_ALL.SetDeformation(deform_new)
        mesh_In.SetDeformation(Deform_Visual)
        [BilinearForm.Assemble() for BilinearForm in [Rhs_F,B_uv_2,B_vp,B_uq,B_Buv]]

        # Set Dirichlet Boundary Conditions
        # 设置Dirichlet边界条件
        
        gfu1.components[0].Set(CF((-omega*y,omega*x,0)),definedon=mesh_ALL.Boundaries('RO'))
        gfu1.components[1].Set(CF((0,0,0.4/0.14**2*(0.14**2 - x**2 - y**2))),definedon=mesh_ALL.Boundaries('OZmin'))
        gfu2.components[0].Set(CF((0,0,0.4/0.14**2*(0.14**2 - x**2 - y**2))),definedon=mesh_ALL.Boundaries('IZmin'))
        gfu.vec.data = BaseVector(gfu1.vec.FV().NumPy() + gfu2.vec.FV().NumPy())
        
        # B_all = BilinearForm(fes,check_unused=False).Assemble()
        # B_all.mat.AsVector().data = Matuv_old.AsVector() + B_uv_2.mat.AsVector() \
        #                           + B_vp.mat.AsVector() + B_uq.mat.AsVector() + B_Ctrial_q.mat.AsVector() + B_Ctest_p.mat.AsVector()
        # print("over")
        # 方形侧面单元内对应圆环面的积分节点IP_element
        # 最多转弧长16 即6pi之内 一圈节点为 multiple*N_Circ 
        # 内部单元参考三角形具有贡献度节点(第一个矩形对应的两个三角形)
        #np.floor向下取整，旋转角度占单元弧长的个数
        N_all = int(np.floor((theta_new / theta0)))
        IP_element1 = []
        IP_element2 = []
        for jj in integral_point_z:
            element1 = []
            element2 = []
            theta_division = math.atan(( -2*h2/H_z*jj+h2 ) / h1) + theta0/2 + theta_new
            for ii in range(2*multiple):
                if theta_new <= (ii+N_all*multiple)*integral_theta0 and theta_division > (ii+N_all*multiple)*integral_theta0:
                    element1.append((ii+N_all*multiple)%(multiple*N_Circ))
                if theta_division <= (ii+N_all*multiple)*integral_theta0 and theta_new+theta0 > (ii+N_all*multiple)*integral_theta0:
                    element2.append((ii+N_all*multiple)%(multiple*N_Circ))
            IP_element1.append(element1)
            IP_element2.append(element2)
        #np.floor向下取整，旋转角度占单元弧长的个数
        N = int(np.floor((theta_new / theta0) % N_Circ))
        #公共积分节点主要与两个矩形单元相关, 寻找公共积分结点
        IP1_11,IP1_12,IP1_21,IP2_12,IP2_21,IP2_22 = [],[],[],[],[],[]
        IP1_11_z,IP1_12_z,IP1_21_z,IP2_12_z,IP2_21_z,IP2_22_z = [],[],[],[],[],[]
        W_IP1_11,W_IP1_12,W_IP1_21,W_IP2_12,W_IP2_21,W_IP2_22 = [],[],[],[],[],[]
        #空间积分节点权重为周长除以节点数
        w_xy = 2*np.pi*r/(multiple*N_Circ)
        for ii in range(Gauss_num):
            #IP11,IP12分别代表与之相关的第一类三角形的第一个和第二个
            IP11 = list(map(lambda x: x+N*multiple, IP_element1_out[ii]))
            IP12 = list(map(lambda x: x+(N+1)*multiple, IP_element1_out[ii]))
            IP21 = list(map(lambda x: x+N*multiple, IP_element2_out[ii]))
            IP22 = list(map(lambda x: x+(N+1)*multiple, IP_element2_out[ii]))

            #IP1,IP2代表两个参考单元
            IP1 = IP_element1[ii]
            IP2 = IP_element2[ii]
            #该z层参考单元1与其他三个单元的积分节点交集 IP1_11为积分节点xy索引, IP1_11_z为积分节点z索引
            IP1_11 += list(set(IP1) & set(IP11))
            IP1_11_z += [integral_point_z[ii] for jj in list(set(IP1) & set(IP11))]
            W_IP1_11 += [w_z[ii]*w_xy for jj in list(set(IP1) & set(IP11))]

            IP1_12 += list(set(IP1) & set(IP12))
            IP1_12_z += [integral_point_z[ii] for jj in list(set(IP1) & set(IP12))]
            W_IP1_12 += [w_z[ii]*w_xy for jj in list(set(IP1) & set(IP12))]

            IP1_21 += list(set(IP1) & set(IP21))
            IP1_21_z += [integral_point_z[ii] for jj in list(set(IP1) & set(IP21))]
            W_IP1_21 += [w_z[ii]*w_xy for jj in list(set(IP1) & set(IP21))]

            #该z层参考单元2与其他三个单元的积分节点交集
            IP2_12 += list(set(IP2) & set(IP12))
            IP2_12_z += [integral_point_z[ii] for jj in list(set(IP2) & set(IP12))]
            W_IP2_12 += [w_z[ii]*w_xy for jj in list(set(IP2) & set(IP12))]

            IP2_21 += list(set(IP2) & set(IP21))
            IP2_21_z += [integral_point_z[ii] for jj in list(set(IP2) & set(IP21))]
            W_IP2_21 += [w_z[ii]*w_xy for jj in list(set(IP2) & set(IP21))]

            IP2_22 += list(set(IP2) & set(IP22))
            IP2_22_z += [integral_point_z[ii] for jj in list(set(IP2) & set(IP22))]
            W_IP2_22 += [w_z[ii]*w_xy for jj in list(set(IP2) & set(IP22))]
        Node_IP1_11 = np.hstack(  [  np.array(integral_point_xy[IP1_11,:]), np.array(list(map(lambda x: x+z_bottom, IP1_11_z))).reshape(-1,1) ]  )
        Node_IP1_12 = np.hstack(  [  np.array(integral_point_xy[IP1_12,:]), np.array(list(map(lambda x: x+z_bottom, IP1_12_z))).reshape(-1,1) ]  )
        Node_IP1_21 = np.hstack(  [  np.array(integral_point_xy[IP1_21,:]), np.array(list(map(lambda x: x+z_bottom, IP1_21_z))).reshape(-1,1) ]  )
        Node_IP2_12 = np.hstack(  [  np.array(integral_point_xy[IP2_12,:]), np.array(list(map(lambda x: x+z_bottom, IP2_12_z))).reshape(-1,1) ]  )
        Node_IP2_21 = np.hstack(  [  np.array(integral_point_xy[IP2_21,:]), np.array(list(map(lambda x: x+z_bottom, IP2_21_z))).reshape(-1,1) ]  )
        Node_IP2_22 = np.hstack(  [  np.array(integral_point_xy[IP2_22,:]), np.array(list(map(lambda x: x+z_bottom, IP2_22_z))).reshape(-1,1) ]  )
        #最底层各个内外单元相交信息
        NodeIP_info = []
        NodeIP_info.append(Node_IP1_11)
        NodeIP_info.append(Node_IP1_12)
        NodeIP_info.append(Node_IP1_21)
        NodeIP_info.append(Node_IP2_12)
        NodeIP_info.append(Node_IP2_21)
        NodeIP_info.append(Node_IP2_22)
        W_IP_info = []
        W_IP_info.append(W_IP1_11)
        W_IP_info.append(W_IP1_12)
        W_IP_info.append(W_IP1_21)
        W_IP_info.append(W_IP2_12)
        W_IP_info.append(W_IP2_21)
        W_IP_info.append(W_IP2_22)
        # AI界面处的单元信息，分成内部1类单元，内部2类单元，外部1类单元，外部2类单元
        Inel_Vinf1 = AIel_Vinf['IN1']
        Inel_Vinf2 = AIel_Vinf['IN2']
        Outel_Vinf1 = AIel_Vinf['OUT1']
        Outel_Vinf2 = AIel_Vinf['OUT2']

        Inel_pinf1 = AIel_pinf['IN1']
        Inel_pinf2 = AIel_pinf['IN2']
        Outel_pinf1 = AIel_pinf['OUT1']
        Outel_pinf2 = AIel_pinf['OUT2']
        
        Vitems = [(Inel_Vinf1[jj+elnum_layer*ii].dofs,                      Outel_Vinf1[(jj+N)%elnum_layer+elnum_layer*ii].dofs, \
                   Outel_Vinf1[(jj+N+1)%elnum_layer+elnum_layer*ii].dofs,   Outel_Vinf2[(jj+N)%elnum_layer+elnum_layer*ii].dofs, \
                   Inel_Vinf2[jj+elnum_layer*ii].dofs,                      Outel_Vinf1[(jj+N+1)%elnum_layer+elnum_layer*ii].dofs,\
                   Outel_Vinf2[(jj+N)%elnum_layer+elnum_layer*ii].dofs,     Outel_Vinf2[(jj+N+1)%elnum_layer+elnum_layer*ii].dofs)\
                for ii in range(layernum_el) for jj in range(elnum_layer)]
        
        pitems = [(Inel_pinf1[jj+elnum_layer*ii].dofs,                      Outel_pinf1[(jj+N)%elnum_layer+elnum_layer*ii].dofs, \
                   Outel_pinf1[(jj+N+1)%elnum_layer+elnum_layer*ii].dofs,   Outel_pinf2[(jj+N)%elnum_layer+elnum_layer*ii].dofs, \
                   Inel_pinf2[jj+elnum_layer*ii].dofs,                      Outel_pinf1[(jj+N+1)%elnum_layer+elnum_layer*ii].dofs,\
                   Outel_pinf2[(jj+N)%elnum_layer+elnum_layer*ii].dofs,     Outel_pinf2[(jj+N+1)%elnum_layer+elnum_layer*ii].dofs)\
                for ii in range(layernum_el) for jj in range(elnum_layer)]
        Get_vertex_inf = [Inel_pinf1[0], Outel_pinf1[N%elnum_layer], Outel_pinf1[(N+1)%elnum_layer], Outel_pinf2[N%elnum_layer]] + \
                         [Inel_pinf2[0], Outel_pinf1[(N+1)%elnum_layer], Outel_pinf2[N%elnum_layer], Outel_pinf2[(N+1)%elnum_layer]]
        vertex_inf = [[v.nr for v in Get_vertex_inf[ii].vertices] for ii in range(8)]
        
        
        if cylinder_backend != 'legacy':
            start_interface = time.time()
            reference_tets = [(CoordsInt if i in (0, 4) else CoordsExt)[vertices]
                              for i, vertices in enumerate(vertex_inf)]
            interface_matrix = cylinder.assemble(NodeIP_info, W_IP_info, reference_tets,
                Vitems, pitems, U_n.vec.FV().NumPy(), r, mu, h)
            print(f'Cylindrical interface: {time.time()-start_interface:.6f} s', flush=True)
        if cylinder_backend in ('legacy', 'compare'):
            print('Start Assemble1')
            start_assemble1_time = time.time()
            unvec = U_n.vec.FV().NumPy()
            ProxyVals0 = GetBasisInfo(vertex_inf,CoordsInt,CoordsExt,NodeIP_info)
            U_Proxy_Vals,p_Proxy_Vals,U_Proxy_grad_Vals = ProxyVals0
            UV_value_list, pq_value_list = GenerateUVMat_single(p_Proxy_Vals, U_Proxy_Vals, W_IP_info, h)
            U_Row_List, U_Col_List, U_Val_List = [], [], []
            Up_Row_List, Up_Col_List, Up_Val_List = [], [], []
            UV_Row_List, UV_Col_List, UV_Val_List = [], [], []
            pq_Row_List, pq_Col_List, pq_Val_List = [], [], []
            for jj in range(len(Vitems)):
                result = GenerateUPMat(U_Proxy_Vals, p_Proxy_Vals, U_Proxy_grad_Vals, Vitems[jj], pitems[jj], num_Vdof, jj%elnum_layer, theta0, NodeIP_info,
                           W_IP_info, unvec, r, mu, UV_value_list, pq_value_list)
                Mat1, Mat2, Mat3, Mat4 = result
                U_Row_List += Mat1['row'] + Mat1['col']
                U_Col_List += Mat1['col'] + Mat1['row']
                U_Val_List += Mat1['val'] + [-ii for ii in Mat1['val']]
                #此处为什么没有另外转置位置的装配  注意：相对应的装配在下方
                Up_Row_List += Mat2['row'] + Mat2['col']
                Up_Col_List += Mat2['col'] + Mat2['row']
                Up_Val_List += Mat2['val'] + [-ii for ii in Mat2['val']]
            
                UV_Row_List += Mat3['row']
                UV_Col_List += Mat3['col']
                UV_Val_List += Mat3['val']

                pq_Row_List += Mat4['row']
                pq_Col_List += Mat4['col']
                pq_Val_List += Mat4['val']
            print('End Assemble1')
            end_assemble1_time = time.time()
            print(f"Assemble1 Time：{end_assemble1_time - start_assemble1_time}s")
        
        

            print('Start Assemble2')
            start_assemble2_time = time.time()
            MatRow, MatCol, MatVal = [],[],[]
            MatRow += U_Row_List
            MatCol += U_Col_List
            MatVal += U_Val_List

            MatRow += Up_Row_List
            MatCol += Up_Col_List
            MatVal += Up_Val_List
        
            MatRow += UV_Row_List
            MatCol += UV_Col_List
            MatVal += UV_Val_List
        
            # MatRow += pq_Row_List
            # MatCol += pq_Col_List
            # MatVal += pq_Val_List
        
            print('End Assemble2')
            end_assemble2_time = time.time()
            print(f"Assemble2 Time：{end_assemble2_time - start_assemble2_time}s")
        
        
        
        if cylinder_backend == 'legacy':
            print('Start Assemble3')
            start_assemble3_time = time.time()
            B_all = BilinearForm(fes,check_unused=False).Assemble()
            B_all.mat.AsVector().data = Matuv_old.AsVector() + B_uv_2.mat.AsVector() + B_Buv.mat.AsVector() + B_vp.mat.AsVector() + B_uq.mat.AsVector()
            B_all_data = list(B_all.mat.COO()) #全部装配数据
            MatRow += list(B_all_data[0])  #非零元素所在行
            MatCol += list(B_all_data[1])  #非零元素所在列
            #取值，tolist将Numpy数组或矩阵转换为Python列表
            MatVal += B_all_data[2].NumPy().tolist()
            print('End Assemble3')
            end_assemble3_time = time.time()
            print(f"Assemble3 Time：{end_assemble3_time - start_assemble3_time}s")
        
        
            print('Start Assemble4')
            start_assemble4_time = time.time()
            K = NGMO.myCOO(MatRow, MatCol, MatVal, all_dof, all_dof, "ngsolve")
            print('End Assemble4')
            end_assemble4_time = time.time()
            print(f"Assemble4 Time：{end_assemble4_time - start_assemble4_time}s")
        else:
            bulk = [Matuv_old, B_uv_2.mat, B_vp.mat, B_uq.mat, B_Buv.mat]
            offsets = cylindrical_volume.offsets+[(0,0)]
            start_merge = time.time()
            K = combine_interface_and_bulk(interface_matrix, bulk, offsets=offsets)
            print(f'Cylindrical merge: {time.time()-start_merge:.6f} s', flush=True)
            if cylinder_backend == 'compare':
                from scipy.sparse import coo_matrix
                from scipy.sparse.linalg import norm as sparse_norm
                from block_solver import csr_matrix
                legacy_interface = coo_matrix((MatVal,(MatRow,MatCol)),
                    shape=(all_dof,all_dof)).tocsr()
                error = sparse_norm(interface_matrix-legacy_interface)/sparse_norm(legacy_interface)
                reference_K = combine_interface_and_bulk(legacy_interface, bulk,
                    offsets=offsets, backend='reference')
                error_k = sparse_norm(csr_matrix(reference_K)-csr_matrix(K))/sparse_norm(csr_matrix(reference_K))
                print(f'Cylindrical comparison: interface={error:.6e} K={error_k:.6e}', flush=True)
                if max(error, error_k) > 5e-12:
                    raise RuntimeError('New cylindrical operator differs from the original')
        
        
        print('Start Comput')
        start_comput_time = time.time()
        res = BaseVector(Rhs_u_old.vec + Rhs_F.vec - K*gfu.vec)
        num.vec.data = BaseVector(cylinder_solver.solve(K, res.FV().NumPy(), fes.FreeDofs()) + gfu.vec.FV().NumPy())
        print('End Comput')
        end_comput_time = time.time()
        print(f"Comput Time：{end_comput_time - start_comput_time}s")
        
        
        U_n.vec.data = num.vec.data[0:Vfes_all.ndof]
        num_Uz_n = np.hstack([U_n.vec.FV().NumPy()[2*N1_in:3*N1_in], U_n.vec.FV().NumPy()[3*N1_in+2*N1_out : 3*N1_in+3*N1_out]])
        Uz_n.vec.data = BaseVector(num_Uz_n)
        
        u_in.vec.data = num.vec.data[0 : 3*N1_in]
        u_out.vec.data = num.vec.data[3*N1_in : 3*N1_in+3*N1_out]
        num_in_ux.vec.data = num.vec.data[0 : N1_in]
        num_in_uy.vec.data = num.vec.data[N1_in : 2*N1_in]
        num_in_uz.vec.data = num.vec.data[2*N1_in : 3*N1_in]
        num_out_ux.vec.data = num.vec.data[3*N1_in : 3*N1_in+N1_out]
        num_out_uy.vec.data = num.vec.data[3*N1_in+N1_out : 3*N1_in+2*N1_out]
        num_out_uz.vec.data = num.vec.data[3*N1_in+2*N1_out : 3*N1_in+3*N1_out]

        num_in_p.vec.data = num.vec.data[3*N1_in+3*N1_out : 3*N1_in+3*N1_out+N2_in]
        num_out_p.vec.data = num.vec.data[3*N1_in+3*N1_out+N2_in : 3*N1_in+3*N1_out+N2_in+N2_out]

        end_all_time = time.time()
        print(f"Total Time：{end_all_time - start_all_time}s")
        
        fluid_eng   = Integrate(InnerProduct(U_n.components[0],U_n.components[0]),mesh_ALL,
                            definedon=mesh_ALL.Materials("mat_int"),element_wise=False)
        fluid_eng  += Integrate(InnerProduct(U_n.components[1],U_n.components[1]),mesh_ALL,
                            definedon=mesh_ALL.Materials("mat_ext"),element_wise=False)
        total_eng = fluid_eng + I_solid*omega**2
        theta_old = theta_new
        print('fluid eng is {}, omega is {}, total eng is {}, theta is {}'.format(fluid_eng, omega, total_eng, theta_new))
        Fluid_Eng.append(fluid_eng)
        Total_Eng.append(total_eng)
        Omega.append(omega)
        Theta.append(theta_new)
        T_Set.append(t_old)
        NumSol_dict = {'t': T_Set, 'fluid_eng': Fluid_Eng, 'total_eng': Total_Eng, 'omega': Omega, 'theta': Theta} 
        if step%4==0:
            perform = savefunc_obj1.Output(mesh=mesh_In,tnow=t_old,
                                    function=[u_in, num_in_ux,num_in_uy,num_in_uz,num_in_p], 
                                    names=['Uin','Unumxin','Unumyin','Unumzin','numpin'],
                                    command='')
            perform = savefunc_obj2.Output(mesh=mesh_Out,tnow=t_old,
                                    function=[u_out, num_out_ux,num_out_uy,num_out_uz,num_out_p], 
                                    names=['Uout','Unumxout','Unumyout','Unumzout','numpout'],
                                    command='')
        np.save(file = os.path.join(Base_Dir,'solu.npy'), arr = U_n.vec.FV().NumPy(), allow_pickle=True)
        np.save(file = os.path.join(Base_Dir,'soldata.npy'), arr = NumSol_dict, allow_pickle=True)
        
if pvdsave:
    savefunc_obj1.Generate_PVD('in_pic.pvd')
    savefunc_obj2.Generate_PVD('out_pic.pvd')
# np.save(file = os.path.join(Base_Dir,'solu.npy'), arr = U_n.vec.FV().NumPy(), allow_pickle=True)
# np.save(file = os.path.join(Base_Dir,'soldata.npy'), arr = NumSol_dict, allow_pickle=True)