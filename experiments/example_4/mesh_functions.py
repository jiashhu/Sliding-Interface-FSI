"""Boundary and volume mesh construction for this propeller."""
import netgen
from ngsolve import *
def Draw(*a,**kw): pass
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
