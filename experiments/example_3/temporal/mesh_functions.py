import netgen
from ngsolve import *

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
